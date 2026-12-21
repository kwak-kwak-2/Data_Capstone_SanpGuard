chrome.runtime.onInstalled.addListener(() => {
  chrome.contextMenus.create({ id: 'export-window', title: '최근 디코딩 구간 PNG·WAV·JSON 저장', contexts: ['page','video'] });
});
chrome.action.onClicked.addListener(async tab => {
  const { enabled = true } = await chrome.storage.local.get('enabled');
  await chrome.storage.local.set({ enabled: !enabled });
  await chrome.action.setBadgeText({ text: enabled ? 'OFF' : 'ON' });
  // A stopped hook cannot recover init bytes. User-initiated restart reloads early injection.
  if (!enabled && tab.id) await chrome.tabs.reload(tab.id);
});
chrome.contextMenus.onClicked.addListener((info, tab) => {
  if (info.menuItemId === 'export-window' && tab?.id) chrome.tabs.sendMessage(tab.id, { command:'export' }).catch(() => {});
});
