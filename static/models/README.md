# 모델 파일 자리

`model.json`을 이 폴더에 넣고 `npm run build` 후 확장을 새로고침하면 그 모델로 판정합니다.
파일이 없으면 임시 규칙 판정기(`rule-v0`)를 씁니다.

`model.json`은 `tools/export_model.py`로 만듭니다. 형식은 `docs/model-contract.md`를 보세요.
