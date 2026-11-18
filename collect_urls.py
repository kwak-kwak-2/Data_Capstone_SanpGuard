"""
YouTube Data API v3 Target URL Collector (Western Creature Horror Short Films Only).

Collects Crypt TV-style physical creature/monster/entity Western horror short
films (<= 20 minutes, >= 3 minutes to exclude teasers/trailers), excluding
gameplay, supercuts/compilations, slow-burn/psychological dramas, and
non-Western uploads. Saves `urls.txt` ready for `extract_features.py`.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

import requests

YOUTUBE_API_BASE = "https://www.googleapis.com/youtube/v3"

# Primary Crypt TV-style creature horror channels: (Name, Handle, RequireCreatureKw)
TARGET_CREATURE_CHANNELS: List[Tuple[str, str, bool]] = [
    ("Crypt TV", "@CryptTV", False),
    ("Bloody Cuts", "@BloodyCutsFilms", False),
    ("Screamfest", "@ScreamfestLA", True),
    ("David F. Sandberg", "@ponysmasher", False),
    ("ALTER", "@WatchALTER", True),
]

CREATURE_CHANNEL_QUERIES: Dict[str, List[str]] = {
    "Crypt TV": [
        '"Crypt TV Monster Universe" "Short Film"',
        '"Short Monster Film" "Crypt TV"',
        '"Featured Creature" "Short Film"',
        '"Short Film" "Crypt TV"',
        "Look-See OR Birch OR Mordeo OR Sunny",
    ],
    "Bloody Cuts": ['"Short Horror Film"', "creature OR monster OR demon"],
    "Screamfest": ['"Short Horror Film" (creature OR monster OR demon)'],
    "David F. Sandberg": ['"Horror Short"'],
    "ALTER": ['"Horror Short Film" (creature OR monster OR demon OR entity)'],
}

BROAD_CREATURE_SHORT_QUERY = (
    '"short horror film" (creature OR monster OR demon OR "crypt tv")'
)

CREATURE_REQUIRED_KEYWORDS: List[str] = [
    "creature",
    "monster",
    "entity",
    "demon",
    "mimic",
    "wendigo",
    "skinwalker",
    "beast",
    "cryptid",
]

EXCLUDED_KEYWORDS: List[str] = [
    "slow burn",
    "psychological",
    "liminal space",
    "analog horror",
    "ambience",
    "asmr",
    "trailer",
    "teaser",
    "compilation",
    "supercut",
    "full season",
    "all episodes",
    "top 10",
    "all jumpscares",
    "horror drama",
    "behind the scenes",
    "explained",
    "reaction",
    "gameplay",
    "walkthrough",
    "let's play",
    "comedy",
    "parody",
    "fright hype",
    "crypt tv culture",
    "coming soon",
]

NON_WESTERN_AUDIO_LANG_PREFIXES = ("ja", "ko", "zh", "th", "vi", "id", "hi")
ISO8601_DURATION_RE = re.compile(
    r"^PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?$"
)


def parse_iso8601_duration(duration_str: str) -> int:
    """Parse an ISO-8601 duration string (e.g. 'PT12M34S') into total seconds."""
    match = ISO8601_DURATION_RE.match(duration_str or "")
    if not match:
        return 0
    hours = int(match.group(1) or 0)
    minutes = int(match.group(2) or 0)
    seconds = int(match.group(3) or 0)
    return hours * 3600 + minutes * 60 + seconds


def find_excluded_keyword(title: str, description: str) -> Optional[str]:
    """Return the first matched excluded keyword in title or description, if any."""
    haystack = f"{title}\n{description}".lower()
    for kw in EXCLUDED_KEYWORDS:
        if kw in haystack:
            return kw
    return None


def api_get(endpoint: str, params: Dict[str, object]) -> Dict[str, object]:
    """Call YouTube Data API v3 GET endpoint and return parsed JSON."""
    url = f"{YOUTUBE_API_BASE}/{endpoint}"
    resp = requests.get(url, params=params, timeout=20)
    if resp.status_code != 200:
        raise RuntimeError(
            f"YouTube API error ({resp.status_code}) on {endpoint}: {resp.text}"
        )
    return resp.json()


def resolve_channel_id(
    api_key: str, channel_name: str, handle: str
) -> Optional[str]:
    """Resolve a YouTube channel ID by handle first, falling back to channel search."""
    try:
        data = api_get(
            "channels",
            {
                "part": "id",
                "forHandle": handle.lstrip("@"),
                "key": api_key,
            },
        )
        items = data.get("items") or []
        if items:
            return str(items[0]["id"])
    except RuntimeError:
        pass

    data = api_get(
        "search",
        {
            "part": "snippet",
            "type": "channel",
            "q": channel_name,
            "maxResults": 3,
            "key": api_key,
        },
    )
    items = data.get("items") or []
    for item in items:
        snippet = item.get("snippet") or {}
        if channel_name.lower() in str(snippet.get("channelTitle", "")).lower():
            return str(item["id"]["channelId"])
    if items:
        return str(items[0]["id"]["channelId"])
    return None


def search_video_ids(
    api_key: str,
    query: str,
    max_results: int = 25,
    channel_id: Optional[str] = None,
    video_license: str = "any",
    video_duration: str = "any",
) -> List[str]:
    """Run YouTube Data API v3 `search.list` and return ordered video IDs."""
    params: Dict[str, object] = {
        "part": "id",
        "type": "video",
        "q": query,
        "maxResults": min(max_results, 50),
        "relevanceLanguage": "en",
        "regionCode": "US",
        "videoLicense": video_license,
        "videoDuration": video_duration,
        "safeSearch": "none",
        "key": api_key,
    }
    if channel_id:
        params["channelId"] = channel_id

    data = api_get("search", params)
    ids: List[str] = []
    for item in data.get("items") or []:
        vid = (item.get("id") or {}).get("videoId")
        if vid:
            ids.append(str(vid))
    return ids


def fetch_video_details(
    api_key: str, video_ids: Iterable[str]
) -> List[Dict[str, object]]:
    """Batch-fetch snippet, contentDetails, and status via `videos.list`."""
    id_list = list(dict.fromkeys(video_ids))
    results: List[Dict[str, object]] = []
    for i in range(0, len(id_list), 50):
        batch = id_list[i : i + 50]
        data = api_get(
            "videos",
            {
                "part": "snippet,contentDetails,status",
                "id": ",".join(batch),
                "key": api_key,
            },
        )
        results.extend(data.get("items") or [])
    return results


def filter_video_candidates(
    items: List[Dict[str, object]],
    min_duration_sec: int,
    max_duration_sec: int,
    seen_ids: Set[str],
    stats: Dict[str, int],
    require_creature_kw: bool = True,
) -> List[Dict[str, object]]:
    """Apply duration (<= 20 min), creature-horror, language, and exclusion filters."""
    accepted: List[Dict[str, object]] = []

    for item in items:
        vid = str(item.get("id") or "")
        if not vid or vid in seen_ids:
            continue

        snippet = item.get("snippet") or {}
        content = item.get("contentDetails") or {}
        status = item.get("status") or {}

        title = str(snippet.get("title") or "").replace("\n", " ").strip()
        description = str(snippet.get("description") or "")
        channel_title = str(snippet.get("channelTitle") or "")
        live_status = str(snippet.get("liveBroadcastContent") or "none")
        audio_lang = str(
            snippet.get("defaultAudioLanguage")
            or snippet.get("defaultLanguage")
            or ""
        ).lower()

        if live_status != "none":
            stats["excluded_live"] += 1
            continue

        if status.get("privacyStatus") not in (None, "public"):
            stats["excluded_private"] += 1
            continue

        if any(
            audio_lang.startswith(prefix)
            for prefix in NON_WESTERN_AUDIO_LANG_PREFIXES
        ):
            stats["excluded_non_western_lang"] += 1
            continue

        matched_kw = find_excluded_keyword(title, description)
        if matched_kw:
            stats["excluded_keyword"] += 1
            continue

        if require_creature_kw:
            haystack = f"{title}\n{description}".lower()
            if not any(kw in haystack for kw in CREATURE_REQUIRED_KEYWORDS):
                stats["excluded_missing_target_kw"] += 1
                continue

        duration_sec = parse_iso8601_duration(str(content.get("duration") or ""))
        if duration_sec < min_duration_sec:
            stats["excluded_too_short"] += 1
            continue

        if duration_sec > max_duration_sec:
            stats["excluded_too_long"] += 1
            continue

        yt_license = str(status.get("license") or "youtube").lower()
        license_type = "cc" if "creative" in yt_license else "standard"

        seen_ids.add(vid)
        accepted.append(
            {
                "video_id": vid,
                "url": f"https://www.youtube.com/watch?v={vid}",
                "domain_type": "short_film",
                "license_type": license_type,
                "duration_sec": duration_sec,
                "title": title,
                "channel_title": channel_title,
            }
        )

    return accepted


def collect_urls(
    api_key: str,
    output_path: Path,
    max_shorts: int = 30,
    min_duration_sec: int = 180,
    max_short_sec: int = 1200,
    cc_only: bool = False,
    append: bool = False,
) -> List[Dict[str, object]]:
    """
    Collect Crypt TV-style Western creature horror short films (<= 20 min,
    no gameplay) via YouTube Data API v3.
    """
    seen_ids: Set[str] = set()
    if append and output_path.exists():
        id_re = re.compile(r"v=([A-Za-z0-9_-]{11})")
        with output_path.open("r", encoding="utf-8") as existing_f:
            for line in existing_f:
                m = id_re.search(line)
                if m:
                    seen_ids.add(m.group(1))
        print(f"Loaded {len(seen_ids)} existing video ID(s) from {output_path} (--append)")

    stats: Dict[str, int] = {
        "excluded_keyword": 0,
        "excluded_missing_target_kw": 0,
        "excluded_too_short": 0,
        "excluded_too_long": 0,
        "excluded_non_western_lang": 0,
        "excluded_live": 0,
        "excluded_private": 0,
    }

    license_passes = ["creativeCommon"] if cc_only else ["creativeCommon", "any"]
    short_candidates: List[Dict[str, object]] = []

    resolved_channels: List[Tuple[str, str, bool]] = []
    for name, handle, req_kw in TARGET_CREATURE_CHANNELS:
        cid = resolve_channel_id(api_key, name, handle)
        if cid:
            resolved_channels.append((name, cid, req_kw))
        else:
            print(f"[WARN] Could not resolve channel ID for {name} ({handle})")

    # Pass 1: Target creature-horror channels (Crypt TV prioritized, CC first)
    for lic in license_passes:
        if len(short_candidates) >= max_shorts:
            break
        for ch_name, cid, req_kw in resolved_channels:
            if len(short_candidates) >= max_shorts:
                break
            queries = CREATURE_CHANNEL_QUERIES.get(ch_name, ['"Short Film"'])
            # Allow Crypt TV to contribute up to 60% of quota; other channels up to 25%
            ch_cap = (
                max(4, (max_shorts * 6) // 10)
                if ch_name == "Crypt TV"
                else max(2, max_shorts // 4)
            )
            ch_collected = 0
            for query in queries:
                if len(short_candidates) >= max_shorts or ch_collected >= ch_cap:
                    break
                vids = search_video_ids(
                    api_key=api_key,
                    query=query,
                    max_results=50,
                    channel_id=cid,
                    video_license=lic,
                    video_duration="any",
                )
                details = fetch_video_details(api_key, vids)
                accepted = filter_video_candidates(
                    details,
                    min_duration_sec=min_duration_sec,
                    max_duration_sec=max_short_sec,
                    seen_ids=seen_ids,
                    stats=stats,
                    require_creature_kw=req_kw,
                )
                take = accepted[: min(ch_cap - ch_collected, max_shorts - len(short_candidates))]
                short_candidates.extend(take)
                ch_collected += len(take)

    # Pass 2: Broad creature short-film query fallback if more are needed
    for lic in license_passes:
        if len(short_candidates) >= max_shorts:
            break
        vids = search_video_ids(
            api_key=api_key,
            query=BROAD_CREATURE_SHORT_QUERY,
            max_results=50,
            video_license=lic,
            video_duration="any",
        )
        details = fetch_video_details(api_key, vids)
        accepted = filter_video_candidates(
            details,
            min_duration_sec=min_duration_sec,
            max_duration_sec=max_short_sec,
            seen_ids=seen_ids,
            stats=stats,
            require_creature_kw=True,
        )
        short_candidates.extend(accepted[: max_shorts - len(short_candidates)])

    short_candidates = short_candidates[:max_shorts]
    short_candidates.sort(key=lambda r: (0 if r["license_type"] == "cc" else 1, -int(r["duration_sec"])))

    file_mode = "a" if (append and output_path.exists()) else "w"
    with output_path.open(file_mode, encoding="utf-8") as f:
        if file_mode == "w":
            f.write(
                "# Western Creature Horror Short Films Only (<= 20 min, auto-collected via YouTube Data API v3)\n"
            )
            f.write("# Format: url,domain_type,license_type\n")
        for row in short_candidates:
            f.write(
                f"# [{row['license_type'].upper()} | {row['duration_sec']}s | {row['channel_title']}] {row['title']}\n"
            )
            f.write(f"{row['url']},{row['domain_type']},{row['license_type']}\n")

    cc_count = sum(1 for r in short_candidates if r["license_type"] == "cc")
    print("=" * 72)
    print("YouTube Data API v3 Collection Summary (Creature Short Films Only)")
    print("=" * 72)
    print(f"Output file            : {output_path}")
    print(f"Short films collected  : {len(short_candidates)} (CC: {cc_count}, Standard: {len(short_candidates) - cc_count})")
    print(f"Duration bounds        : {min_duration_sec}s ~ {max_short_sec}s (<= 20 min)")
    print(f"Filtered out           : {stats}")
    return short_candidates


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect Western creature horror short films (<= 20 min, no gameplay) via YouTube Data API v3."
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=os.environ.get("YOUTUBE_API_KEY", ""),
        help="YouTube Data API v3 key (default: $YOUTUBE_API_KEY)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("urls.txt"),
        help="Output URL list path (default: urls.txt)",
    )
    parser.add_argument(
        "--max-shorts",
        type=int,
        default=30,
        help="Maximum short_film URLs to collect (default: 30)",
    )
    parser.add_argument(
        "--min-duration",
        type=int,
        default=180,
        help="Minimum video duration in seconds (default: 180 = 3 min, excludes trailers/teasers)",
    )
    parser.add_argument(
        "--max-short-sec",
        type=int,
        default=1200,
        help="Maximum short_film duration in seconds (default: 1200 = 20 min)",
    )
    parser.add_argument(
        "--cc-only",
        action="store_true",
        help="Only collect Creative Commons (videoLicense='creativeCommon') videos",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Preserve existing URLs in output file and append only new unique URLs",
    )
    args = parser.parse_args()

    if not args.api_key:
        print(
            "ERROR: YOUTUBE_API_KEY is not set. Provide --api-key or set YOUTUBE_API_KEY env var.",
            file=sys.stderr,
        )
        sys.exit(1)

    collect_urls(
        api_key=args.api_key,
        output_path=args.output,
        max_shorts=args.max_shorts,
        min_duration_sec=args.min_duration,
        max_short_sec=args.max_short_sec,
        cc_only=args.cc_only,
        append=args.append,
    )


if __name__ == "__main__":
    main()
