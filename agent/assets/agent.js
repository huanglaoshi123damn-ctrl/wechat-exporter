const TOKEN = new URLSearchParams(window.location.search).get('token') || '';
const els = {
  accountSelect: document.getElementById('account-select'),
  prepareRetry: document.getElementById('prepare-retry-btn'),
  chatSearch: document.getElementById('chat-search'),
  filterRow: document.getElementById('filter-row'),
  chatList: document.getElementById('chat-list'),
  chatLoading: document.getElementById('chat-loading'),
  chatEmpty: document.getElementById('chat-empty'),
  sessionCount: document.getElementById('session-count'),
  selectedCount: document.getElementById('selected-count'),
  clearSelection: document.getElementById('clear-selection-btn'),
  selectAll: document.getElementById('select-all-btn'),
  welcome: document.getElementById('welcome-state'),
  turnList: document.getElementById('turn-list'),
  readinessHint: document.getElementById('readiness-hint'),
  conversationTitle: document.getElementById('conversation-title'),
  conversationSubtitle: document.getElementById('conversation-subtitle'),
  scopeBadge: document.getElementById('scope-badge'),
  form: document.getElementById('question-form'),
  input: document.getElementById('question-input'),
  send: document.getElementById('send-btn'),
  composerNote: document.getElementById('composer-note-text'),
  evidenceNote: document.getElementById('evidence-note'),
  newChat: document.getElementById('new-chat-btn'),
  contactsTab: document.getElementById('contacts-tab'),
  contactsPanel: document.getElementById('contacts-panel'),
  historyTab: document.getElementById('history-tab'),
  historyPanel: document.getElementById('history-panel'),
  historyList: document.getElementById('history-list'),
  historySearch: document.getElementById('history-search'),
  historyStatus: document.getElementById('history-status'),
  historyNew: document.getElementById('history-new'),
  historyScope: document.getElementById('history-scope'),
  historyRename: document.getElementById('history-rename'),
  historyDelete: document.getElementById('history-delete'),
  historyDialog: document.getElementById('history-dialog'),
  historyForm: document.getElementById('history-edit-form'),
  historyDialogTitle: document.getElementById('history-dialog-title'),
  historyDialogNote: document.getElementById('history-dialog-note'),
  historyTitleField: document.getElementById('history-title-field'),
  historyTitleInput: document.getElementById('history-title-input'),
  historyCancel: document.getElementById('history-cancel'),
  historyConfirm: document.getElementById('history-confirm'),
  modelPill: document.getElementById('model-pill'),
  modelStatusText: document.getElementById('model-status-text'),
  exportBtn: document.getElementById('export-btn'),
  settingsBtn: document.getElementById('settings-btn'),
  settingsModal: document.getElementById('settings-modal'),
  settingsClose: document.getElementById('settings-close'),
  settingsCancel: document.getElementById('settings-cancel'),
  settingsSave: document.getElementById('settings-save'),
  llmProvider: document.getElementById('llm-provider'),
  llmBase: document.getElementById('llm-base-input'),
  llmKey: document.getElementById('llm-key-input'),
  llmModel: document.getElementById('llm-model-input'),
  allowRemote: document.getElementById('allow-remote-checkbox'),
  remoteConsent: document.getElementById('remote-consent'),
  privacyBanner: document.getElementById('privacy-banner'),
  settingsStatus: document.getElementById('settings-status'),
  toast: document.getElementById('toast'),
};

const state = {
  boot: null, account: '', sessions: [], selected: new Set(), recentlyDeselected: [], filter: 'all',
  turns: [], model: null, sending: false, accountPreparing: false,
  conversationId: '', conversationTitle: '', conversationBusy: false,
  historyOpen: false, historyRows: [], historyStatus: '', historyRequest: 0, historyAction: '',
  syncRevision: -1, syncTimer: 0, syncAccount: '', syncPolling: false,
};

function authHeaders() { return TOKEN ? { 'X-Auth-Token': TOKEN } : {}; }

function newConversationId() {
  if (window.crypto?.randomUUID) return window.crypto.randomUUID().replace(/-/g, '');
  return `${Date.now().toString(36)}${Math.random().toString(36).slice(2)}`;
}

function conversationStorageKey(account = state.account) {
  return `wechat-agent-conversation:${account}`;
}

function rememberConversationId() {
  try {
    window.localStorage.setItem(conversationStorageKey(), state.conversationId);
  } catch (_) {
    // 隐私模式禁用 localStorage 时不影响当前页面内的多轮对话。
  }
}

function selectionStorageKey(account = state.account, conversationId = state.conversationId) {
  return `wechat-agent-selection:${account}:${conversationId}`;
}

function readSavedSelection(account = state.account, id = state.conversationId) {
  try {
    const value = JSON.parse(window.localStorage.getItem(selectionStorageKey(account, id)));
    if (Array.isArray(value)) return value.filter(name => typeof name === 'string' && name);
  } catch (_) { /* storage unavailable or invalid */ }
  return null;
}

function rememberSelection() {
  if (!state.account || !state.conversationId) return;
  try {
    window.localStorage.setItem(selectionStorageKey(), JSON.stringify([...state.selected]));
  } catch (_) { /* storage unavailable */ }
}

function conversationUrl(account = state.account, id = state.conversationId) {
  return `/api/agent/conversation?${new URLSearchParams({ account, conversation_id: id })}`;
}

function applyConversation(id, data = {}) {
  const names = readSavedSelection(state.account, id) ?? data.selected_usernames ?? [];
  const available = new Set(state.sessions.map(row => String(row.username || '')));
  state.conversationId = id;
  state.conversationTitle = data.title || '';
  state.selected = new Set(state.sessions.length ? names.filter(name => available.has(name)) : names);
  state.recentlyDeselected = [];
  state.turns = (data.turns || [])
    .filter(turn => turn.role === 'user' || turn.role === 'assistant')
    .map(turn => turn.role === 'user'
      ? { role: 'user', text: turn.content || '' }
      : { role: 'assistant', text: turn.content || '', citations: turn.citations || [],
          attachments: turn.attachments || [], warning: turn.warning || '', transcriptions: turn.transcriptions || [], content_reads: turn.content_reads || [] });
  rememberConversationId();
  resetConversationView();
}

function resetConversationView() {
  els.input.value = '';
  els.input.style.height = 'auto';
  els.evidenceNote.textContent = '';
  renderTurns();
  renderChats();
  updateSelectionMeta();
  renderHistory();
}

async function restoreConversation() {
  const account = state.account;
  if (!account) return;
  let id = '';
  try { id = window.localStorage.getItem(conversationStorageKey(account)) || ''; }
  catch (_) { /* storage unavailable */ }
  if (!id) { applyConversation(newConversationId()); return; }
  state.conversationBusy = true;
  updateSelectionMeta();
  try {
    const data = await request(conversationUrl(account, id));
    if (state.account === account) applyConversation(id, data);
  } catch (error) {
    if (state.account === account) {
      // Keep the saved pointer intact so a refresh can retry a transient failure.
      toast(`恢复对话失败：${error.message}`);
    }
  } finally {
    state.conversationBusy = false;
    updateSelectionMeta();
  }
}

function showHistory(open) {
  state.historyOpen = open;
  els.contactsPanel.classList.toggle('hidden', open);
  els.historyPanel.classList.toggle('hidden', !open);
  els.contactsTab.setAttribute('aria-pressed', String(!open));
  els.historyTab.setAttribute('aria-pressed', String(open));
  if (open) loadHistory();
}

function renderHistory() {
  if (!state.historyOpen) return;
  const labels = new Map(state.sessions.map(row => [row.username, row.name || row.username]));
  const query = els.historySearch.value.trim().toLowerCase();
  const fragment = document.createDocumentFragment();
  for (const row of state.historyRows) {
    const names = (readSavedSelection(state.account, row.conversation_id) ?? row.selected_usernames)
      .map(name => labels.get(name) || name);
    if (query && ![row.title, ...names].some(text => text.toLowerCase().includes(query))) continue;
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'history-item';
    button.dataset.id = row.conversation_id;
    button.setAttribute('aria-current', String(row.conversation_id === state.conversationId));
    button.disabled = state.sending || state.conversationBusy || state.accountPreparing;
    const title = document.createElement('strong');
    title.textContent = row.title;
    title.title = row.title;
    const scope = document.createElement('span');
    scope.textContent = names.join('、') || '未保存聊天对象';
    scope.title = scope.textContent;
    const meta = document.createElement('span');
    meta.textContent = `${citationTime(row.updated_at).replace('T', ' ').slice(0, 16)} · ${row.message_count} 条消息`;
    button.append(title, scope, meta);
    fragment.append(button);
  }
  const hasRows = Boolean(fragment.childElementCount);
  els.historyList.replaceChildren(fragment);
  els.historyStatus.textContent = state.historyStatus || (hasRows ? '' : query ? '没有匹配的对话' : '还没有已保存的对话');
  els.historyStatus.classList.toggle('hidden', !els.historyStatus.textContent);
}

async function loadHistory() {
  const account = state.account;
  const requestId = ++state.historyRequest;
  if (!account) { renderHistory(); return; }
  state.historyStatus = state.historyRows.length ? '' : '正在读取历史对话…';
  renderHistory();
  try {
    const data = await request(`/api/agent/conversations?${new URLSearchParams({ account })}`);
    if (requestId !== state.historyRequest || account !== state.account) return;
    if (!Array.isArray(data.conversations)) throw new Error('历史对话列表格式无效');
    state.historyRows = data.conversations;
    state.historyStatus = '';
  } catch (error) {
    if (requestId !== state.historyRequest || account !== state.account) return;
    state.historyStatus = `读取历史失败：${error.message}`;
  }
  renderHistory();
}

async function openHistoryConversation(id) {
  if (id === state.conversationId || state.sending || state.conversationBusy || state.accountPreparing) return;
  state.conversationBusy = true;
  updateSelectionMeta();
  renderHistory();
  try {
    const data = await request(conversationUrl(state.account, id));
    if (!data.turns.length) throw new Error('对话不存在或已被删除');
    applyConversation(id, data);
  } catch (error) {
    toast(error.message);
    loadHistory();
  } finally {
    state.conversationBusy = false;
    updateSelectionMeta();
    renderHistory();
    els.historyList.querySelector('[aria-current="true"]')?.focus();
  }
}

function startNewConversation({ keepSelection = true } = {}) {
  if (!state.account || state.sending || state.conversationBusy || state.accountPreparing) return;
  state.conversationId = newConversationId();
  state.conversationTitle = '';
  state.turns = [];
  if (!keepSelection) state.selected.clear();
  state.recentlyDeselected = [];
  rememberConversationId();
  rememberSelection();
  resetConversationView();
  els.input.focus();
}

function openHistoryDialog(action) {
  if (!state.conversationTitle || state.sending || state.conversationBusy || state.accountPreparing) return;
  const deleting = action === 'delete';
  state.historyAction = action;
  els.historyDialogTitle.textContent = deleting ? '删除历史对话？' : '重命名对话';
  els.historyDialogNote.textContent = deleting ? `仅删除「${state.conversationTitle}」的智能体问答记录，不影响微信聊天或原件。` : '';
  els.historyTitleField.classList.toggle('hidden', deleting);
  els.historyTitleInput.value = state.conversationTitle;
  els.historyConfirm.textContent = deleting ? '删除' : '保存';
  els.historyDialog.showModal();
  if (deleting) els.historyCancel.focus();
  else { els.historyTitleInput.focus(); els.historyTitleInput.select(); }
}

async function submitHistoryEdit(event) {
  event.preventDefault();
  if (state.conversationBusy || state.sending) return;
  const deleting = state.historyAction === 'delete';
  const title = els.historyTitleInput.value.trim();
  if (!deleting && !title) { toast('请输入对话名称'); return; }
  const url = conversationUrl();
  const storageKey = selectionStorageKey();
  state.conversationBusy = true;
  els.historyConfirm.disabled = els.historyCancel.disabled = true;
  updateSelectionMeta();
  let deleted = false;
  try {
    const result = await request(url, deleting ? { method: 'DELETE' } : {
      method: 'PATCH', body: JSON.stringify({ title }),
    });
    if (deleting) {
      deleted = true;
      try { window.localStorage.removeItem(storageKey); } catch (_) { /* storage unavailable */ }
    } else state.conversationTitle = result.title;
    els.historyDialog.close();
  } catch (error) {
    els.historyDialogNote.textContent = error.message;
  } finally {
    state.conversationBusy = false;
    els.historyConfirm.disabled = els.historyCancel.disabled = false;
    if (deleted) startNewConversation({ keepSelection: false });
    updateSelectionMeta();
    if (!els.historyDialog.open && state.historyOpen) loadHistory();
  }
}

async function request(path, options = {}) {
  const response = await fetch(path, {
    ...options,
    headers: { 'Content-Type': 'application/json', ...authHeaders(), ...(options.headers || {}) },
  });
  if (!response.ok) {
    let detail = `${response.status} ${response.statusText}`;
    try {
      const body = await response.json();
      if (typeof body.detail === 'string') detail = body.detail;
      else if (body.detail) detail = JSON.stringify(body.detail);
    } catch (_) { /* noop */ }
    throw new Error(detail);
  }
  return response.json();
}

let toastTimer = 0;
function toast(text, duration = 2600) {
  els.toast.textContent = text;
  els.toast.classList.remove('hidden');
  window.clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => els.toast.classList.add('hidden'), duration);
}

function currentAccount() {
  return (state.boot?.accounts || []).find((item) => item.folder === state.account) || null;
}
function accountTitle(account) {
  const nickname = String(account?.nickname || '').trim();
  const wechatId = String(account?.alias || '').trim();
  if (nickname && wechatId) return `${nickname}（微信号：${wechatId}）`;
  if (wechatId) return `微信号：${wechatId}`;
  if (nickname) return nickname;
  return account?.username || account?.folder || '微信账号';
}
function typeLabel(session) { return session.is_group ? '群聊' : '联系人'; }
function shortDate(value) { return value ? String(value).replace(/^20\d\d-/, '') : ''; }
function formatCount(value) {
  const number = Number(value);
  if (!Number.isFinite(number)) return '—';
  return number >= 10000 ? `${(number / 10000).toFixed(1)} 万` : String(number);
}

function updateProviderUi(provider, resetDefaults = false) {
  const remote = provider === 'deepseek' || provider === 'custom';
  els.remoteConsent.classList.toggle('hidden', !remote);
  els.privacyBanner.classList.toggle('remote', remote);
  if (provider === 'deepseek') {
    els.privacyBanner.textContent = '选择 DeepSeek 后，聊天选段会发送到 DeepSeek。必须勾选下方确认才能启用。';
    if (resetDefaults) {
      els.llmBase.value = 'https://api.deepseek.com/v1';
      els.llmModel.value = 'deepseek-chat';
    }
  } else if (provider === 'local') {
    els.privacyBanner.textContent = '聊天内容只在本机处理；这里只连接 localhost / 127.0.0.1。';
    if (resetDefaults) {
      els.llmBase.value = 'http://127.0.0.1:11434/v1';
      els.llmModel.value = '';
    }
  } else {
    els.privacyBanner.textContent = '该地址不是本机地址；聊天选段会发送到你填写的服务。必须明确确认后才能启用。';
  }
  if (!remote) els.allowRemote.checked = false;
  if (resetDefaults) {
    els.settingsStatus.className = 'settings-status';
    els.settingsStatus.textContent = remote
      ? '填写 API Key、勾选数据外发确认后点击“保存并检测”'
      : '填写模型地址后点击“保存并检测”';
  }
}

function setModelStatus(status) {
  state.model = status;
  els.modelPill.classList.remove('checking', 'extractive');
  if (!status) {
    els.modelPill.classList.add('checking');
    els.modelStatusText.textContent = '检测本地模型…';
    els.modelPill.title = '正在检测本机模型';
    return;
  }
  if (status.reachable) {
    els.modelStatusText.textContent = status.provider === 'deepseek'
      ? 'DeepSeek 已连接'
      : (status.provider === 'remote' ? '云端模型已连接' : '本地模型已连接');
    els.modelPill.title = `${status.model || '模型'} · ${status.base_url || ''}`;
  } else {
    els.modelPill.classList.add('extractive');
    els.modelStatusText.textContent = '本地摘录模式';
    els.modelPill.title = status.note || '模型未连接';
  }
  if (status.base_url) els.llmBase.value = status.base_url;
  if (status.model) els.llmModel.value = status.model;
  if (status.provider === 'deepseek') els.llmProvider.value = 'deepseek';
  else if (status.provider === 'local') els.llmProvider.value = 'local';
  else if (status.provider === 'remote') els.llmProvider.value = 'custom';
  if (status.allow_remote) els.allowRemote.checked = true;
  els.llmKey.placeholder = status.has_api_key
    ? '已保存 API Key；留空不修改，输入新 Key 可替换'
    : '输入 API Key；例如 DeepSeek 的 sk- 开头 Key';
  updateProviderUi(els.llmProvider.value);
}

async function loadModelStatus() {
  try {
    const status = await request('/api/agent/status');
    setModelStatus(status);
    return status;
  } catch (error) {
    setModelStatus({ reachable: false, note: `模型状态读取失败：${error.message}` });
    return null;
  }
}

function renderAccountOptions() {
  const accounts = state.boot?.accounts || [];
  els.accountSelect.replaceChildren();
  if (!accounts.length) {
    const option = document.createElement('option');
    option.textContent = '未发现微信账号';
    option.value = '';
    els.accountSelect.appendChild(option);
    els.accountSelect.disabled = true;
    return;
  }
  els.accountSelect.disabled = state.accountPreparing || state.sending || state.conversationBusy;
  accounts.forEach((account) => {
    const option = document.createElement('option');
    option.value = account.folder;
    option.textContent = `${accountTitle(account)}${account.messages_ready ? '' : '（未准备数据）'}`;
    els.accountSelect.appendChild(option);
  });
  els.accountSelect.value = state.account;
  const selected = currentAccount();
  els.prepareRetry.classList.toggle(
    'hidden', state.accountPreparing || !selected || Boolean(selected.messages_ready),
  );
}

async function loadBootstrap() {
  state.boot = await request('/api/bootstrap');
  const accounts = state.boot.accounts || [];
  if (!accounts.length) state.account = '';
  else {
    const remembered = accounts.find((item) => item.folder === state.boot.last_account && item.messages_ready);
    const ready = accounts.find((item) => item.messages_ready);
    state.account = (remembered || ready || accounts[0]).folder;
  }
  renderAccountOptions();
  await activateCurrentAccount();
  loadModelStatus();
}

function waitMs(milliseconds) {
  return new Promise((resolve) => window.setTimeout(resolve, milliseconds));
}

function setPreparationState(progress = 0, message = '') {
  state.accountPreparing = true;
  els.accountSelect.disabled = true;
  els.chatEmpty.classList.add('hidden');
  els.chatLoading.classList.remove('hidden');
  els.chatLoading.textContent = `${message || '正在准备微信数据…'}${progress ? `（${progress}%）` : ''}`;
  els.readinessHint.textContent = '正在后台提取密钥并准备联系人、会话和消息数据库，请保持微信运行。';
  updateSelectionMeta();
}

async function waitForPreparationJob(jobId) {
  while (true) {
    const job = await request(`/api/jobs/${encodeURIComponent(jobId)}`);
    setPreparationState(job.progress || 0, job.message || '正在准备微信数据…');
    if (job.status === 'done') return job;
    if (job.status === 'error') {
      const detail = String(job.error || '账号准备失败').replace(/^[A-Za-z]+Error:\s*/, '');
      throw new Error(detail);
    }
    if (job.status === 'cancelled') throw new Error('账号准备已取消');
    await waitMs(500);
  }
}

async function prepareCurrentAccount() {
  const account = currentAccount();
  if (!account || state.accountPreparing) return;
  state.accountPreparing = true;
  state.sessions = [];
  state.selected.clear();
  state.recentlyDeselected = [];
  renderChats();
  updateSelectionMeta();
  try {
    setPreparationState(1, '正在启动账号准备…');
    const started = await request('/api/agent/prepare-account', {
      method: 'POST',
      body: JSON.stringify({ account: state.account }),
    });
    const finished = await waitForPreparationJob(started.job);
    const preparedAccount = finished.result?.account;
    if (preparedAccount) {
      const index = (state.boot?.accounts || []).findIndex((item) => item.folder === state.account);
      if (index >= 0) {
        state.boot.accounts[index] = {
          ...state.boot.accounts[index],
          ...preparedAccount,
          core_ready: true,
          messages_ready: true,
        };
      }
    }
    renderAccountOptions();
    toast('账号准备完成，正在加载联系人…', 3600);
    await restoreConversation();
    await startLiveSync();
    await loadSessions({ preserveSelection: true });
    const problems = finished.result?.problems || [];
    if (problems.length) toast(`账号已加载，但${problems[0]}`, 5200);
  } catch (error) {
    els.chatLoading.classList.add('hidden');
    els.chatEmpty.classList.remove('hidden');
    els.chatEmpty.textContent = `账号准备失败：${error.message}`;
    els.readinessHint.textContent = '请先登录这个微信账号并保持微信运行，然后重新选择账号再试。';
    toast(error.message, 7000);
  } finally {
    state.accountPreparing = false;
    renderAccountOptions();
    updateSelectionMeta();
  }
}

function stopLiveSyncPolling() {
  if (state.syncTimer) window.clearInterval(state.syncTimer);
  state.syncTimer = 0;
  state.syncRevision = -1;
  state.syncAccount = '';
  state.syncPolling = false;
}

async function startLiveSync() {
  if (!state.account) return;
  try {
    const status = await request('/api/agent/sync/start', {
      method: 'POST',
      body: JSON.stringify({ account: state.account }),
    });
    state.syncAccount = state.account;
    state.syncRevision = Number(status.revision ?? -1);
    if (state.syncTimer) window.clearInterval(state.syncTimer);
    state.syncTimer = window.setInterval(pollLiveSync, 3000);
  } catch (error) {
    toast(`实时同步启动失败：${error.message}`, 5200);
  }
}

async function pollLiveSync() {
  if (!state.account || state.accountPreparing || state.syncAccount !== state.account) return;
  if (state.syncPolling) return;
  state.syncPolling = true;
  try {
    const account = state.account;
    const status = await request('/api/agent/sync');
    if (state.account !== account || state.syncAccount !== account) return;
    const revision = Number(status.revision ?? -1);
    if (revision !== state.syncRevision) {
      const loaded = await loadSessions({ preserveSelection: true, silent: true });
      if (loaded && state.account === account) state.syncRevision = revision;
      if (status.error) toast(`实时同步有部分失败：${status.error}`, 6000);
    }
  } catch (_) {
    // 网络短暂中断时保留当前列表，下一轮继续探测。
  } finally {
    state.syncPolling = false;
  }
}

async function activateCurrentAccount() {
  const account = currentAccount();
  if (!account) {
    stopLiveSyncPolling();
    state.conversationId = '';
    state.turns = [];
    renderTurns();
    await loadSessions();
    return;
  }
  if (!account.messages_ready) {
    stopLiveSyncPolling();
    await prepareCurrentAccount();
    return;
  }
  await restoreConversation();
  await startLiveSync();
  await loadSessions({ preserveSelection: true });
}

async function loadSessions({ preserveSelection = false, silent = false } = {}) {
  const loadingAccount = state.account;
  if (!preserveSelection) {
    state.selected.clear();
    state.recentlyDeselected = [];
  }
  if (!silent) {
    state.sessions = [];
    renderChats();
    updateSelectionMeta();
  }
  const account = currentAccount();
  if (!account) {
    els.chatLoading.classList.add('hidden');
    els.chatEmpty.classList.remove('hidden');
    els.chatEmpty.textContent = '未发现可用的微信账号';
    els.readinessHint.textContent = '请先完成微信数据准备，或在“导出 / 备份”中检查账号状态。';
    return;
  }
  if (!silent) {
    els.chatLoading.classList.remove('hidden');
    els.chatEmpty.classList.add('hidden');
  }
  try {
    const result = await request(`/api/sessions?account=${encodeURIComponent(state.account)}`);
    if (state.account !== loadingAccount) return;
    if (!Array.isArray(result.sessions)) throw new Error('聊天列表格式无效');
    state.sessions = result.sessions;
    if (preserveSelection) {
      const available = new Set(state.sessions.map((item) => String(item.username || '')));
      state.selected = new Set([...state.selected].filter((name) => available.has(name)));
      state.recentlyDeselected = state.recentlyDeselected.filter((name) => available.has(name));
      rememberSelection();
    }
    els.sessionCount.textContent = formatCount(state.sessions.length);
    els.readinessHint.textContent = account.messages_ready
      ? '提示：图片、文件和语音中的内容需要先在“导出 / 备份”中准备后，才更容易被分析。'
      : '当前账号还没有准备好的聊天数据。请先打开“导出 / 备份”，完成密钥和会话索引。';
  } catch (error) {
    if (state.account !== loadingAccount) return;
    if (silent) return false;
    els.chatEmpty.textContent = `读取聊天失败：${error.message}`;
    els.chatEmpty.classList.remove('hidden');
    toast(error.message);
    return false;
  } finally {
    if (!silent && state.account === loadingAccount) {
      els.chatLoading.classList.add('hidden');
    }
  }
  renderChats();
  updateSelectionMeta();
  renderHistory();
  return true;
}
function filteredSessions() {
  const query = els.chatSearch.value.trim().toLowerCase();
  const sessions = state.sessions.filter((session) => {
    if (state.filter === 'group' && !session.is_group) return false;
    if (state.filter === 'contact' && session.is_group) return false;
    if (!query) return true;
    const haystack = `${session.name || ''} ${session.username || ''} ${session.summary || ''}`.toLowerCase();
    return haystack.includes(query);
  });
  // 已勾选的聊天始终置顶；刚取消勾选的聊天排在未勾选区域最前面。
  const recentRank = new Map(
    state.recentlyDeselected.map((username, index) => [username, index]),
  );
  return sessions.sort((left, right) => {
    const leftName = String(left.username || '');
    const rightName = String(right.username || '');
    const leftSelected = state.selected.has(leftName);
    const rightSelected = state.selected.has(rightName);
    if (leftSelected !== rightSelected) return leftSelected ? -1 : 1;
    if (leftSelected) return 0;
    const leftRank = recentRank.has(leftName) ? recentRank.get(leftName) : Number.MAX_SAFE_INTEGER;
    const rightRank = recentRank.has(rightName) ? recentRank.get(rightName) : Number.MAX_SAFE_INTEGER;
    return leftRank - rightRank;
  });
}

function renderChats() {
  const sessions = filteredSessions();
  const scrollTop = els.chatList.scrollTop;
  const existing = new Map([...els.chatList.children].map(row => [row.dataset.username, row]));
  const wanted = new Set(sessions.map(session => String(session.username || '')));
  for (const [username, row] of existing) {
    if (!wanted.has(username)) { row.remove(); existing.delete(username); }
  }
  if (!sessions.length) {
    const hasFilter = Boolean(els.chatSearch.value || state.filter !== 'all');
    els.chatEmpty.classList.toggle('hidden', Boolean(state.sessions.length && hasFilter));
    if (!els.chatEmpty.classList.contains('hidden')) {
      els.chatEmpty.textContent = state.sessions.length ? '没有符合筛选条件的聊天' : '没有找到聊天';
    }
    updateSelectAllLabel();
    return;
  }
  els.chatEmpty.classList.add('hidden');
  const setText = (node, value) => { if (node.textContent !== value) node.textContent = value; };
  let position = els.chatList.firstElementChild;
  sessions.forEach((session) => {
    const username = String(session.username || '');
    let row = existing.get(username);
    if (row) {
      const selected = state.selected.has(username);
      row.classList.toggle('selected', selected);
      const checkbox = row.querySelector('.chat-check');
      if (checkbox.checked !== selected) checkbox.checked = selected;
      setText(row.querySelector('.chat-name'), session.name || username);
      setText(row.querySelector('.chat-type'), typeLabel(session));
      setText(row.querySelector('.chat-meta span:first-child'), `${formatCount(session.count)} 条`);
      setText(row.querySelector('.chat-meta span:last-child'), shortDate(session.last_time_text));
      setText(row.querySelector('.chat-summary'), session.summary || username);
    } else {
      row = document.createElement('label');
      row.className = `chat-item${state.selected.has(username) ? ' selected' : ''}`;
      row.dataset.username = username;
      const checkbox = document.createElement('input');
      checkbox.type = 'checkbox';
      checkbox.className = 'chat-check';
      checkbox.checked = state.selected.has(username);
      checkbox.addEventListener('change', () => {
        if (checkbox.checked) {
          state.selected.add(username);
          state.recentlyDeselected = state.recentlyDeselected.filter((item) => item !== username);
        } else {
          state.selected.delete(username);
          state.recentlyDeselected = [
            username,
            ...state.recentlyDeselected.filter((item) => item !== username),
          ];
        }
        rememberSelection();
        row.classList.toggle('selected', checkbox.checked);
        updateSelectionMeta();
        renderChats();
      });
      const main = document.createElement('div');
      main.className = 'chat-main';
      const nameLine = document.createElement('div');
      nameLine.className = 'chat-name-line';
      const name = document.createElement('span');
      name.className = 'chat-name';
      name.textContent = session.name || username;
      const type = document.createElement('span');
      type.className = 'chat-type';
      type.textContent = typeLabel(session);
      nameLine.append(name, type);
      const meta = document.createElement('div');
      meta.className = 'chat-meta';
      const count = document.createElement('span');
      count.textContent = `${formatCount(session.count)} 条`;
      const date = document.createElement('span');
      date.textContent = shortDate(session.last_time_text);
      meta.append(count, date);
      const summary = document.createElement('div');
      summary.className = 'chat-summary';
      summary.textContent = session.summary || username;
      main.append(nameLine, meta, summary);
      row.append(checkbox, main);
    }
    if (row !== position) els.chatList.insertBefore(row, position);
    position = row.nextElementSibling;
  });
  els.chatList.scrollTop = scrollTop;
  updateSelectAllLabel();
}

function updateSelectAllLabel() {
  const visible = filteredSessions();
  const allSelected = visible.length > 0 && visible.every((session) => state.selected.has(String(session.username || '')));
  els.selectAll.textContent = allSelected ? '取消全选' : '全选';
}

function updateSelectionMeta() {
  const selectedSessions = state.sessions.filter((session) => state.selected.has(String(session.username || '')));
  const count = selectedSessions.length;
  const pending = state.selected.size > count;
  els.selectedCount.textContent = pending ? '正在恢复选择…' : count ? `已选择 ${count} 个聊天` : '未选择';
  const busy = state.sending || state.conversationBusy || state.accountPreparing;
  els.clearSelection.disabled = state.conversationBusy || !state.selected.size;
  els.accountSelect.disabled = busy;
  els.newChat.disabled = els.historyNew.disabled = busy || !state.account;
  for (const button of [els.historyRename, els.historyDelete, els.historyScope]) {
    button.disabled = busy;
    button.classList.toggle('hidden', !state.conversationTitle);
  }
  els.send.disabled = busy || !state.conversationId || pending || !count || !els.input.value.trim();
  if (count === 1) {
    const session = selectedSessions[0];
    els.conversationTitle.textContent = session.name || session.username;
    els.conversationSubtitle.textContent = `${typeLabel(session)} · ${formatCount(session.count)} 条消息 · 只读取这个聊天`;
    els.scopeBadge.textContent = '仅选中聊天';
    els.composerNote.textContent = '只基于这个聊天记录作答';
  } else if (count > 1) {
    els.conversationTitle.textContent = `${count} 个聊天`;
    els.conversationSubtitle.textContent = selectedSessions.map((item) => item.name || item.username).join(' · ');
    els.scopeBadge.textContent = `${count} 个聊天范围`;
    els.composerNote.textContent = `只基于这 ${count} 个聊天记录作答`;
  } else {
    els.conversationTitle.textContent = '聊天智能体';
    els.conversationSubtitle.textContent = '从左边勾选聊天，然后开始提问';
    els.scopeBadge.textContent = '仅选中聊天';
    els.composerNote.textContent = '基于你选中的聊天记录作答';
  }
  if (state.conversationTitle) els.conversationTitle.textContent = state.conversationTitle;
  els.conversationTitle.title = els.conversationTitle.textContent;
  updateSelectAllLabel();
}

function appendInlineMarkdown(container, text) {
  const value = String(text || '');
  const pattern = /\*\*([^*\n]+)\*\*/g;
  let cursor = 0;
  let match;
  while ((match = pattern.exec(value)) !== null) {
    if (match.index > cursor) container.appendChild(document.createTextNode(value.slice(cursor, match.index)));
    const strong = document.createElement('strong');
    strong.textContent = match[1];
    container.appendChild(strong);
    cursor = match.index + match[0].length;
  }
  if (cursor < value.length) container.appendChild(document.createTextNode(value.slice(cursor)));
}

function renderMarkdown(container, text) {
  container.replaceChildren();
  const lines = String(text || '').split(/\r?\n/);
  let list = null;
  let paragraph = null;
  const flushParagraph = () => {
    if (paragraph) {
      container.appendChild(paragraph);
      paragraph = null;
    }
  };
  const flushList = () => {
    if (list) {
      container.appendChild(list);
      list = null;
    }
  };
  lines.forEach((line) => {
    const trimmed = line.trim();
    if (!trimmed) {
      flushParagraph();
      flushList();
      return;
    }
    const heading = /^#{2,4}\s+(.+)$/.exec(trimmed);
    if (heading) {
      flushParagraph();
      flushList();
      const title = document.createElement('h4');
      appendInlineMarkdown(title, heading[1]);
      container.appendChild(title);
      return;
    }
    const bullet = /^[-*•]\s+(.+)$/.exec(trimmed);
    if (bullet) {
      flushParagraph();
      if (!list) list = document.createElement('ul');
      const item = document.createElement('li');
      appendInlineMarkdown(item, bullet[1]);
      list.appendChild(item);
      return;
    }
    flushList();
    if (!paragraph) paragraph = document.createElement('p');
    if (paragraph.childNodes.length) paragraph.appendChild(document.createElement('br'));
    appendInlineMarkdown(paragraph, trimmed);
  });
  flushParagraph();
  flushList();
}

function fileUrl(path) {
  const base = `/api/file?path=${encodeURIComponent(path || '')}`;
  return TOKEN ? `${base}&token=${encodeURIComponent(TOKEN)}` : base;
}

function attachmentTypeLabel(kind) {
  return { file: '文件', image: '图片', video: '视频', voice: '语音', link: '链接' }[kind] || '附件';
}

function attachmentLink(path, label, downloadName = '') {
  const link = document.createElement('a');
  link.className = 'attachment-action';
  link.href = fileUrl(path);
  link.target = '_blank';
  link.rel = 'noopener';
  link.textContent = label;
  if (downloadName) link.download = downloadName;
  return link;
}

function attachmentUrlLink(url, label) {
  const link = document.createElement('a');
  link.className = 'attachment-action';
  link.href = url;
  link.target = '_blank';
  link.rel = 'noopener';
  link.textContent = label;
  return link;
}

function renderAttachments(content, attachments) {
  if (!attachments?.length) return;
  const block = document.createElement('section');
  block.className = 'attachments-block';
  const head = document.createElement('div');
  head.className = 'attachments-head';
  head.textContent = `相关附件 · ${attachments.length}`;
  const grid = document.createElement('div');
  grid.className = 'attachments-grid';
  attachments.forEach((attachment) => {
    const card = document.createElement('article');
    card.className = `attachment-card kind-${attachment.kind || 'file'}${attachment.available ? '' : ' missing'}`;
    const preview = document.createElement('div');
    preview.className = 'attachment-preview';
    if (attachment.kind === 'image' && attachment.available && attachment.path) {
      const link = document.createElement('a');
      link.className = 'attachment-image-link';
      link.href = fileUrl(attachment.path);
      link.target = '_blank';
      link.rel = 'noopener';
      const image = document.createElement('img');
      image.src = fileUrl(attachment.path);
      image.alt = attachment.name || '聊天图片';
      image.loading = 'lazy';
      link.appendChild(image);
      preview.appendChild(link);
    } else if (attachment.kind === 'video' && attachment.available && attachment.path) {
      const video = document.createElement('video');
      video.controls = true;
      video.preload = 'metadata';
      video.src = fileUrl(attachment.path);
      if (attachment.poster) video.poster = fileUrl(attachment.poster);
      preview.appendChild(video);
    } else if (attachment.kind === 'voice' && attachment.available && attachment.path) {
      const audio = document.createElement('audio');
      audio.controls = true;
      audio.preload = 'metadata';
      audio.src = fileUrl(attachment.path);
      preview.appendChild(audio);
    } else {
      if (attachment.kind === 'video' && attachment.poster) {
        const image = document.createElement('img');
        image.src = fileUrl(attachment.poster);
        image.alt = attachment.name || '视频封面';
        image.loading = 'lazy';
        preview.appendChild(image);
      }
      const icon = document.createElement('span');
      icon.className = 'attachment-icon';
      icon.textContent = attachment.kind === 'image' ? '图' : attachment.kind === 'video' ? '▶' : attachment.kind === 'voice' ? '声' : attachment.kind === 'link' ? '链' : '文';
      preview.appendChild(icon);
    }
    const body = document.createElement('div');
    body.className = 'attachment-body';
    const name = document.createElement('div');
    name.className = 'attachment-name';
    name.textContent = attachment.name || `${attachmentTypeLabel(attachment.kind)}原件`;
    const meta = document.createElement('div');
    meta.className = 'attachment-meta';
    meta.textContent = `${attachment.sender || '未知发送人'} · ${citationTime(attachment.time) || '时间未知'}`;
    const state = document.createElement('div');
    state.className = `attachment-state${attachment.available ? '' : ' missing'}`;
    state.textContent = attachment.available ? attachmentTypeLabel(attachment.kind) :
      ({ decode_failed: '图片解密失败', voice_decode_failed: '语音解码失败', lookup_failed: '媒体定位失败', not_found: '未找到本地媒体' }[attachment.media_status] || '原件缺失');
    body.append(name, meta, state);
    if (attachment.available) {
      const actions = document.createElement('div');
      actions.className = 'attachment-actions';
      if (attachment.kind === 'image' && attachment.path) {
        actions.appendChild(attachmentLink(attachment.path, '打开原图'));
      } else if (attachment.kind === 'link' && attachment.url) {
        actions.appendChild(attachmentUrlLink(attachment.url, '打开链接'));
      } else if (attachment.path) {
        actions.appendChild(attachmentLink(attachment.path, attachment.kind === 'video' ? '打开视频' : attachment.kind === 'voice' ? '播放语音' : '打开原件'));
        actions.appendChild(attachmentLink(attachment.path, '下载', attachment.name || ''));
      }
      body.appendChild(actions);
    }
    card.append(preview, body);
    grid.appendChild(card);
  });
  block.append(head, grid);
  content.appendChild(block);
}

function addTurn(turn) {
  state.turns.push(turn);
  renderTurns();
}
// Keep persisted message IDs intact; use a per-answer display index only.
function citationPresentation(text, citations) {
  const labels = new Map();
  let next = 1;
  const known = new Set(citations.map(row => row.evidence_id).filter(Boolean));
  const displayText = String(text || '').replace(/\[(m_[0-9a-f]{64}|E\d+)\]/g, (full, id) => {
    if (!known.has(id)) return '[引用未匹配]';
    if (!labels.has(id)) labels.set(id, next++);
    return `[${labels.get(id)}]`;
  });
  citations.forEach(row => {
    if (!labels.has(row.evidence_id)) labels.set(row.evidence_id, next++);
  });
  return { text: displayText, labels };
}

function citationTime(value) {
  const text = String(value || '');
  // ISO timestamps from exact search are UTC; display in the browser's local zone.
  if (!/T.*(?:Z|[+-]\d{2}:\d{2})$/.test(text)) return text;
  const date = new Date(text);
  if (Number.isNaN(date.getTime())) return text;
  const pad = n => String(n).padStart(2, '0');
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())} ${pad(date.getHours())}:${pad(date.getMinutes())}:${pad(date.getSeconds())}`;
}

function renderTurns() {
  const hasTurns = state.turns.length > 0;
  els.welcome.classList.toggle('hidden', hasTurns);
  els.turnList.classList.toggle('hidden', !hasTurns);
  els.turnList.replaceChildren();
  if (!hasTurns) return;
  state.turns.forEach((turn) => {
    const article = document.createElement('article');
    article.className = `turn turn-${turn.role}`;
    if (turn.role === 'user') {
      const wrap = document.createElement('div');
      wrap.className = 'turn-user';
      const bubble = document.createElement('div');
      bubble.className = 'user-bubble';
      bubble.textContent = turn.text;
      wrap.appendChild(bubble);
      article.appendChild(wrap);
      els.turnList.appendChild(article);
      return;
    }
    const row = document.createElement('div');
    row.className = 'assistant-row';
    const avatar = document.createElement('div');
    avatar.className = 'assistant-avatar';
    avatar.textContent = '聊';
    const content = document.createElement('div');
    content.className = 'assistant-content';
    const bubble = document.createElement('div');
    bubble.className = `assistant-bubble${turn.loading ? ' loading' : ''}${turn.error ? ' error-bubble' : ''}`;
    if (turn.loading) bubble.textContent = '正在读取选中的聊天并整理答案…';
    // Hide malformed tool replies saved before the backend started rejecting them.
    const rawToolReply = /<\s*\/?\s*(?:tool_calls?|arg_key|arg_value)(?=[:\s>])/i.test(turn.text || '');
    const answerText = rawToolReply ? '这一轮没有生成可用的回答，请查看下方聊天依据或重新提问。' : turn.text;
    const presentation = citationPresentation(answerText, turn.citations || []);
    if (!turn.loading) renderMarkdown(bubble, presentation.text);
    content.appendChild(bubble);
    if (turn.warning) {
      const warning = document.createElement('div');
      warning.className = 'answer-warning';
      warning.textContent = turn.warning;
      content.appendChild(warning);
    }
    (turn.content_reads || []).forEach((item) => {
      const block = document.createElement('section'); block.className = 'transcription-block';
      const title = document.createElement('strong'); title.textContent = item.kind === 'image' ? '图片 OCR' : '文件正文'; block.appendChild(title);
      const text = document.createElement('p'); text.textContent = item.text || '（没有识别到文字）'; block.appendChild(text);
      if (item.cached) { const cached = document.createElement('span'); cached.textContent = ' · 已使用缓存'; block.appendChild(cached); }
      content.appendChild(block);
    });
    renderAttachments(content, turn.attachments || []);
    (turn.transcriptions || []).forEach((item) => {
      const block = document.createElement('section');
      block.className = 'transcription-block';
      const title = document.createElement('strong');
      title.textContent = '语音转写';
      const raw = document.createElement('p');
      raw.textContent = `原始：${item.text || '（空）'}`;
      block.append(title, raw);
      if (item.corrected_text && item.corrected_text !== item.text) {
        const corrected = document.createElement('p');
        corrected.textContent = `校正：${item.corrected_text}`;
        block.appendChild(corrected);
      }
      if (item.meaning) {
        const meaning = document.createElement('p');
        meaning.textContent = `含义：${item.meaning}`;
        block.appendChild(meaning);
      }
      if (item.cached) { const cached = document.createElement('span'); cached.textContent = ' · 已使用缓存'; block.appendChild(cached); }
      content.appendChild(block);
    });
    if (turn.citations?.length) {
      const block = document.createElement('details');
      block.className = 'citations-block';
      const summary = document.createElement('summary');
      summary.textContent = `查看 ${turn.citations.length} 条聊天依据`;
      const citations = document.createElement('div');
      citations.className = 'citations';
      [...turn.citations].sort((a, b) => presentation.labels.get(a.evidence_id) - presentation.labels.get(b.evidence_id)).forEach((citation) => {
        const card = document.createElement('div');
        card.className = 'citation';
        const head = document.createElement('div');
        head.className = 'citation-head';
        head.textContent = `[${presentation.labels.get(citation.evidence_id)}] ${citation.chat_name || '聊天记录'}`;
        const meta = document.createElement('div');
        meta.className = 'citation-meta';
        meta.textContent = `${citation.sender || '未知发送人'} · ${citationTime(citation.time)}`;
        const text = document.createElement('div');
        text.className = 'citation-text';
        text.textContent = citation.text || '';
        const details = document.createElement('div');
        details.className = 'citation-details';
        details.textContent = `${citation.kind || '消息'} · local_id ${citation.local_id || '—'}`;
        card.append(head, meta, text, details);
        citations.appendChild(card);
      });
      block.append(summary, citations);
      content.appendChild(block);
    }
    row.append(avatar, content);
    article.appendChild(row);
    els.turnList.appendChild(article);
  });
  els.turnList.scrollTop = els.turnList.scrollHeight;
}

async function sendQuestion() {
  const question = els.input.value.trim();
  if (!question || state.sending || state.conversationBusy || state.accountPreparing) return;
  if (!state.conversationId) { toast('请先新建对话或打开一条历史对话'); return; }
  if ([...state.selected].some(name => !state.sessions.some(session => String(session.username || '') === name))) {
    toast('请等待聊天列表加载完成');
    return;
  }
  if (!state.selected.size) {
    toast('请先在左边勾选至少一个聊天');
    return;
  }
  state.sending = true;
  els.input.value = '';
  els.input.style.height = 'auto';
  updateSelectionMeta();
  renderHistory();
  const selectedSnapshot = Array.from(state.selected);
  addTurn({ role: 'user', text: question });
  const assistantTurn = { role: 'assistant', text: '', loading: true, citations: [], attachments: [] };
  addTurn(assistantTurn);
  try {
    const result = await request('/api/agent/query', {
      method: 'POST',
      body: JSON.stringify({
        account: state.account, usernames: selectedSnapshot, question,
        conversation_id: state.conversationId,
      }),
    });
    if (result.conversation_id) {
      state.conversationId = result.conversation_id;
      rememberConversationId();
    }
    state.conversationTitle = result.conversation_title || state.conversationTitle;
    assistantTurn.loading = false;
    assistantTurn.text = result.answer || '没有得到答案。';
    assistantTurn.warning = result.warning || '';
    assistantTurn.citations = result.citations || [];
    assistantTurn.attachments = result.attachments || [];
    assistantTurn.transcriptions = result.transcriptions || [];
    assistantTurn.content_reads = result.content_reads || [];
    const loaded = Object.values(result.coverage?.messages_loaded || {}).reduce((sum, value) => sum + Number(value || 0), 0);
    const attachmentNote = assistantTurn.attachments.length ? ` · ${assistantTurn.attachments.length} 个附件` : '';
    els.evidenceNote.textContent = `已读取 ${loaded} 条消息 · ${assistantTurn.citations.length} 条依据${attachmentNote}`;
    renderTurns();
  } catch (error) {
    assistantTurn.loading = false;
    assistantTurn.error = true;
    assistantTurn.text = `回答失败：${error.message}`;
    renderTurns();
    toast(error.message);
  } finally {
    state.sending = false;
    if (state.historyOpen) loadHistory();
    els.input.focus();
    updateSelectionMeta();
  }
}

function openSettings() {
  els.settingsModal.classList.remove('hidden');
  els.settingsStatus.className = 'settings-status';
  els.settingsStatus.textContent = state.model?.note || '';
  els.llmKey.value = '';
  updateProviderUi(els.llmProvider.value);
  (state.model?.base_url ? els.llmBase : els.llmKey).focus();
}
function closeSettings() { els.settingsModal.classList.add('hidden'); }

async function saveSettings() {
  const provider = els.llmProvider.value;
  const baseUrl = els.llmBase.value.trim();
  const model = els.llmModel.value.trim();
  const apiKey = els.llmKey.value.trim();
  const allowRemote = provider !== 'local' && els.allowRemote.checked;
  els.settingsSave.disabled = true;
  els.settingsStatus.className = 'settings-status';
  els.settingsStatus.textContent = provider === 'deepseek' ? '正在连接 DeepSeek…' : '正在检测模型服务…';
  try {
    const status = await request('/api/agent/config', {
      method: 'POST',
      body: JSON.stringify({
        base_url: baseUrl,
        model,
        api_key: apiKey || null,
        allow_remote: allowRemote,
      }),
    });
    els.llmKey.value = '';
    setModelStatus(status);
    els.settingsStatus.className = `settings-status ${status.reachable ? 'ok' : 'warn'}`;
    els.settingsStatus.textContent = status.reachable
      ? `已连接：${status.model}`
      : `${status.note}。应用仍可使用本地摘录模式。`;
    if (status.reachable) {
      setTimeout(closeSettings, 650);
      toast(status.provider === 'deepseek' ? 'DeepSeek 已连接' : '模型已连接');
    } else {
      toast('已保存；当前使用本地摘录模式');
    }
  } catch (error) {
    els.settingsStatus.className = 'settings-status warn';
    els.settingsStatus.textContent = error.message;
    toast(error.message);
  } finally {
    els.settingsSave.disabled = false;
  }
}

function toggleAllVisible() {
  const visible = filteredSessions();
  const allSelected = visible.length > 0 && visible.every((session) => state.selected.has(String(session.username || '')));
  const visibleNames = visible.map((session) => String(session.username || ''));
  visible.forEach((session) => {
    const username = String(session.username || '');
    if (allSelected) state.selected.delete(username);
    else state.selected.add(username);
  });
  if (allSelected) state.recentlyDeselected = visibleNames;
  else {
    const visibleSet = new Set(visibleNames);
    state.recentlyDeselected = state.recentlyDeselected.filter((item) => !visibleSet.has(item));
  }
  rememberSelection();
  renderChats();
  updateSelectionMeta();
}

els.accountSelect.addEventListener('change', async () => {
  if (state.sending || state.conversationBusy) return;
  stopLiveSyncPolling();
  state.account = els.accountSelect.value;
  state.conversationTitle = '';
  state.historyRows = [];
  state.historyStatus = '';
  state.historyRequest++;
  els.historySearch.value = '';
  renderHistory();
  state.sessions = [];
  state.selected.clear();
  state.recentlyDeselected = [];
  renderChats();
  updateSelectionMeta();
  state.conversationId = '';
  state.turns = [];
  els.evidenceNote.textContent = '';
  renderTurns();
  await activateCurrentAccount();
  if (state.historyOpen) loadHistory();
});
els.prepareRetry.addEventListener('click', prepareCurrentAccount);
els.chatSearch.addEventListener('input', renderChats);
els.filterRow.addEventListener('click', (event) => {
  const button = event.target.closest('[data-filter]');
  if (!button) return;
  state.filter = button.dataset.filter;
  els.filterRow.querySelectorAll('[data-filter]').forEach((item) => item.classList.toggle('active', item === button));
  renderChats();
});
els.selectAll.addEventListener('click', toggleAllVisible);
els.clearSelection.addEventListener('click', () => {
  state.selected.clear();
  state.recentlyDeselected = [];
  rememberSelection();
  renderChats();
  updateSelectionMeta();
});
els.form.addEventListener('submit', (event) => {
  event.preventDefault();
  sendQuestion();
});
els.input.addEventListener('input', () => {
  els.input.style.height = 'auto';
  els.input.style.height = `${Math.min(els.input.scrollHeight, 130)}px`;
  updateSelectionMeta();
});
els.input.addEventListener('keydown', (event) => {
  if (event.key === 'Enter' && !event.shiftKey) {
    event.preventDefault();
    sendQuestion();
  }
});
els.newChat.addEventListener('click', () => startNewConversation());
els.historyNew.addEventListener('click', () => startNewConversation());
els.contactsTab.addEventListener('click', () => showHistory(false));
els.historyTab.addEventListener('click', () => showHistory(true));
els.historyScope.addEventListener('click', () => { showHistory(false); els.chatSearch.focus(); });
els.historySearch.addEventListener('input', renderHistory);
els.historyList.addEventListener('click', event => {
  const button = event.target.closest('button[data-id]');
  if (button) openHistoryConversation(button.dataset.id);
});
els.historyRename.addEventListener('click', () => openHistoryDialog('rename'));
els.historyDelete.addEventListener('click', () => openHistoryDialog('delete'));
els.historyCancel.addEventListener('click', () => els.historyDialog.close());
els.historyForm.addEventListener('submit', submitHistoryEdit);
els.historyDialog.addEventListener('cancel', event => {
  if (state.conversationBusy) event.preventDefault();
});
els.settingsBtn.addEventListener('click', openSettings);
els.modelPill.addEventListener('click', openSettings);
els.settingsClose.addEventListener('click', closeSettings);
els.settingsCancel.addEventListener('click', closeSettings);
els.settingsSave.addEventListener('click', saveSettings);
els.llmProvider.addEventListener('change', () => updateProviderUi(els.llmProvider.value, true));
els.settingsModal.addEventListener('click', (event) => {
  if (event.target === els.settingsModal) closeSettings();
});
document.addEventListener('keydown', (event) => {
  if (event.key === 'Escape') closeSettings();
});
els.exportBtn.addEventListener('click', () => {
  const suffix = TOKEN ? `?token=${encodeURIComponent(TOKEN)}` : '';
  window.location.href = `/${suffix}`;
});
document.querySelectorAll('.suggestions [data-prompt]').forEach((button) => {
  button.addEventListener('click', () => {
    els.input.value = button.dataset.prompt || '';
    els.input.focus();
    updateSelectionMeta();
  });
});

async function init() {
  renderTurns();
  updateSelectionMeta();
  try {
    await loadBootstrap();
  } catch (error) {
    els.readinessHint.textContent = `应用连接失败：${error.message}。请从应用主窗口重新打开。`;
    toast(error.message, 5000);
  }
}
init();
