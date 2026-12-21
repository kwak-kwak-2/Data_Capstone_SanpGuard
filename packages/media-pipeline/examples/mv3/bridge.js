// Only control commands cross the isolated/MAIN boundary. No cookies, URLs or media bytes.
const command = name => window.dispatchEvent(new CustomEvent('kjg-media-command', { detail:name }));
chrome.storage.local.get({ enabled:true }).then(({enabled}) => command(enabled ? 'start' : 'stop'));
chrome.storage.onChanged.addListener(changes => { if(changes.enabled) command(changes.enabled.newValue ? 'start' : 'stop'); });
chrome.runtime.onMessage.addListener(message => { if(message.command === 'export') command('export'); });
