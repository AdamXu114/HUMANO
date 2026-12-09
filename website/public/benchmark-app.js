(() => {
  'use strict';
  const { published, benchmark, updatesFeed = [], submissions = {}, metricIcons = {}, modelOrigins = {} } = window.HUMANO_LEADERBOARD_DATA;
  const $ = selector => document.querySelector(selector);
  const table = $('#leaderboard-table');
  const search = $('#benchmark-search');
  const dialog = $('#benchmark-detail');
  const esc = value => String(value ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const safeUrl = value => { try { const url = new URL(value); return ['http:', 'https:'].includes(url.protocol) ? url.href : ''; } catch { return ''; } };
  const score = value => typeof value === 'number' && Number.isFinite(value) && value >= 0 && value <= 100;
  const format = value => score(value) ? value.toFixed(1) : '—';
  const dateText = value => /^\d{4}-\d{2}-\d{2}$/.test(value || '') ? new Date(value + 'T00:00:00Z').toLocaleDateString('en-US', { year: 'numeric', month: 'short', day: 'numeric', timeZone: 'UTC' }) : (value || 'Not provided');
  const link = (value, label) => safeUrl(value) ? `<a href="${esc(safeUrl(value))}" target="_blank" rel="noopener noreferrer">${esc(label)} ↗</a>` : '';
  const reportUrl = document.querySelector('.benchmark-report').href;
  const defaultSort = 'average';
  const params = new URLSearchParams(window.location.search);
  let protocol = params.get('protocol') === 'joint' ? 'joint' : 'per-suite', split = params.get('split') === 'ood' ? 'ood' : 'id', sort = defaultSort, descending = true;
  let displayedRows = [];
  let detailTrigger = null;
  const sourceFor = () => protocol === 'joint' ? benchmark.joint[split] : published[split === 'id' ? 'idResults' : 'oodResults'];
  const metricValue = (row, key) => key === 'average' ? row.reportedAverage : key === 'suiteAverage' ? row.suiteAverage : row.scores?.[Number(key)];
  const rankValue = row => metricValue(row, sort);
  const averageName = () => split === 'id' ? '100-task Avg.' : 'Avg.';
  const resetSort = () => { sort = defaultSort; descending = true; };
  const activeName = columns => sort === 'average' ? averageName() : sort === 'suiteAverage' ? '8-suite Avg.' : columns[Number(sort)];
  const isComplete = (row, columns) => score(row.reportedAverage) && Array.isArray(row.scores) && columns.every((_, i) => score(row.scores[i]));
  const team = row => row.organization || '';
  const shortTeam = row => row.organizationShort || team(row);
  const origin = row => Object.hasOwn(modelOrigins, row.model) ? modelOrigins[row.model] : {};
  const modelName = row => { const o = origin(row); return o.displaySymbol && o.displaySubscript ? `${esc(o.displaySymbol)}<sub>${esc(o.displaySubscript)}</sub>` : esc(row.model); };
  const originMarkup = row => {
    const o = origin(row);
    const validLogo = typeof o.logo === 'string' && /^assets\/model-logos\/[a-zA-Z0-9_.-]+\.(svg|png|webp|jpg|jpeg)$/i.test(o.logo);
    if (!validLogo) return '';
    const title = o.kind === 'implementation' ? `${o.name} — implementation reference` : (o.fullName || o.name || 'Model brand');
    return `<span class="model-origin" title="${esc(title)}"><img class="model-origin-logo" src="${esc(o.logo)}" alt="${esc(o.name || 'Model logo')}" width="20" height="20"></span>`;
  };
  const iconFor = name => metricIcons[split]?.[name] || {};
  const iconMarkup = name => {
    const { src } = iconFor(name);
    // Use local image paths from data.js; missing assets fall back to a neutral letter tile.
    return src ? `<span class="metric-icon-slot"><img src="${esc(src)}" alt="" width="28" height="28"><span class="metric-icon-fallback" hidden aria-hidden="true">${esc(name[0])}</span></span>` : `<span class="metric-icon-slot"><span class="metric-icon-fallback" aria-hidden="true">${esc(name[0])}</span></span>`;
  };
  const rowLinks = row => [link(row.modelUrl, 'Website'), link(row.code, 'Code')].filter(Boolean).join('');
  const updateType = type => ({ 'BASELINE RELEASE':'Benchmark release', 'NEW MODEL':'New model', 'RESULTS UPDATE':'Results update','BENCHMARK UPDATE':'Benchmark update', 'PROTOCOL RELEASE':'Protocol release' }[String(type || '').toUpperCase()] || type || 'Update');
  const protocolName = value => value === 'joint' ? 'Joint' : 'Per-Suite';

  function render({ preserveSortFocus = false } = {}) {
    document.body.dataset.split = split;
    const source = sourceFor();
    const rows = source.rows.map((row, index) => ({ ...(submissions[row.submissionId] || {}), ...row, index, complete: isComplete(row, source.columns) }));
    const complete = rows.filter(row => row.complete);
    const ranks = new Map(complete.filter(row => score(rankValue(row))).map(row => [row.index, 1 + complete.filter(other => rankValue(other) > rankValue(row)).length]));
    const query = search.value.trim().toLowerCase();
    displayedRows = rows.filter(row => `${row.model} ${team(row)} ${shortTeam(row)} ${origin(row).name || ""} ${origin(row).fullName || ""}`.toLowerCase().includes(query)).sort((a, b) => {
      if (a.complete !== b.complete) return a.complete ? -1 : 1;
      const av = rankValue(a), bv = rankValue(b);
      if (score(av) !== score(bv)) return score(av) ? -1 : 1;
      const byScore = score(av) ? (descending ? bv - av : av - bv) : 0;
      return byScore || ((score(b.reportedAverage) ? b.reportedAverage : -1) - (score(a.reportedAverage) ? a.reportedAverage : -1)) || a.model.localeCompare(b.model) || a.index - b.index;
    });
    const best = key => Math.max(...complete.map(row => metricValue(row, key)).filter(score));
    const heading = (name, key) => {
      const active = sort === key;
      const isAverage = key === 'average' || key === 'suiteAverage';
      const averageIcon = split === 'ood' ? 'ood' : key === 'suiteAverage' ? 'suite' : 'task';
      const description = iconFor(name).description;
      return `<th scope="col" class="score-heading${active ? ' sorted-col' : ''}${isAverage ? ' average-col' : ''}"${active ? ` aria-sort="${descending ? 'descending' : 'ascending'}"` : ''}><button type="button" data-sort="${key}" aria-label="Sort by ${esc(name)}${active && descending ? ', ascending' : ', descending'}"${description ? ` title="${esc(description)}"` : ''}>${isAverage ? `<span class="metric-icon-slot" aria-hidden="true"><img src="assets/benchmark-icons/avg-${averageIcon}-bold.svg" alt=""></span>` : iconMarkup(name)}<span class="metric-label"><span>${esc(name)}</span><span class="sort-arrow" aria-hidden="true">${active ? (descending ? '↓' : '↑') : '↕'}</span></span></button></th>`;
    };
    const cell = (row, value, key) => `<td class="score-cell${sort === key ? ' sorted-col' : ''}${key === 'average' ? ' average-col' : ''}${row.complete && score(value) && value === best(key) ? ' best' : ''}"><span class="score-value"${key === 'average' && row.averageBasis ? ` title="${esc(row.averageBasis)} average"` : ''}>${format(value)}</span></td>`;
    const rankMarkup = rank => rank == null ? '<span class="rank-number unranked">—</span>' : `<span class="rank-number${rank === 1 ? ' rank-gold' : rank === 2 ? ' rank-silver' : rank === 3 ? ' rank-bronze' : ''}" aria-label="Rank ${rank}">${String(rank).padStart(2, '0')}</span>`;
    const groupName = split === 'id' ? 'Task suites' : 'Distribution shifts';
    table.innerHTML = `<colgroup><col class="rank-width"><col class="model-width"><col class="contributor-width"></colgroup><colgroup><col class="average-width">${split === 'id' ? '<col class="average-width">' : ''}</colgroup><colgroup>${source.columns.map(() => '<col>').join('')}</colgroup><thead><tr class="column-groups"><th scope="colgroup" colspan="3" class="identity-group">Model information</th><th scope="colgroup" colspan="${split === 'id' ? 2 : 1}" class="overall-group">Overall</th><th scope="colgroup" colspan="${source.columns.length}" class="metrics-group">${groupName}</th></tr><tr><th scope="col" class="rank-cell">Rank</th><th scope="col" class="model-cell">Model</th><th scope="col" class="contributor-cell">Contributor</th>${heading(averageName(), 'average')}${split === 'id' ? heading('8-suite Avg.', 'suiteAverage') : ''}${source.columns.map((column, i) => heading(column, String(i))).join('')}</tr></thead><tbody>${displayedRows.map((row, index) => `<tr${row.complete ? '' : ' class="incomplete-row"'}><td class="rank-cell">${rankMarkup(ranks.get(row.index))}</td><th scope="row" class="model-cell"><button type="button" class="model-detail-button" data-detail="${index}" aria-label="View ${esc(row.model)} profile and submission details"><span class="model-identity">${originMarkup(row)}<span class="model-display-name">${modelName(row)}</span></span><svg viewBox="0 0 16 16" width="13" height="13" fill="none" stroke="currentColor" stroke-width="1.3" aria-hidden="true"><path d="M6 3.5 10.5 8 6 12.5"/></svg></button>${rowLinks(row) ? `<div class="model-links">${rowLinks(row)}</div>` : ''}</th><td class="contributor-cell" title="${esc(team(row))}">${esc(shortTeam(row) || '—')}</td>${cell(row, row.reportedAverage, 'average')}${split === 'id' ? cell(row, row.suiteAverage, 'suiteAverage') : ''}${source.columns.map((_, i) => cell(row, row.scores?.[i], String(i))).join('')}</tr>`).join('')}</tbody>`;
    table.querySelectorAll('.metric-icon-slot img').forEach(img => { const fallback = () => { img.hidden = true; img.nextElementSibling.hidden = false; }; img.addEventListener('error', fallback, { once: true }); if (img.complete && !img.naturalWidth) fallback(); });
    table.querySelectorAll('.model-origin-logo').forEach(img => { const hide = () => { img.closest(".model-origin").hidden = true; }; img.addEventListener('error', hide, { once: true }); if (img.complete && !img.naturalWidth) hide(); });
    const empty = $('#benchmark-empty');
    const hasRows = displayedRows.length > 0;
    $('.result-scroll').hidden = !hasRows;
    empty.hidden = hasRows;
    if (!hasRows) empty.innerHTML = rows.length ? '<strong>No matching models</strong><p>Try a different model, developer or contributor name.</p><button type="button" id="clear-benchmark-search">Clear search</button>' : `<strong>${protocol === 'joint' ? 'Joint' : 'Per-Suite'} ${split.toUpperCase()} results forthcoming</strong><p>No results have been published for this setting.</p>${protocol === 'joint' ? '<button type="button" id="view-per-suite">View Per-Suite results →</button>' : ''}`;
    const name = activeName(source.columns);
    $('#benchmark-count').textContent = `${query ? `${displayedRows.length} of ${rows.length}` : rows.length} ${rows.length === 1 ? 'model' : 'models'} · Success rate (%)`;
    $('#benchmark-sort-label').textContent = rows.length ? `Rank by ${name} ${descending ? '↓' : '↑'}` : '';
    const select = $('#benchmark-rank-by');
    select.innerHTML = `<option value="average">${averageName()}</option>${split === 'id' ? '<option value="suiteAverage">8-suite Avg.</option>' : ''}${source.columns.map((column, i) => `<option value="${i}">${esc(column)}</option>`).join('')}`;
    select.value = sort; select.disabled = !rows.length;
    const direction = $('#benchmark-sort-direction'); direction.textContent = descending ? '↓' : '↑'; direction.disabled = !rows.length; direction.title = descending ? 'Descending display order' : 'Ascending display order'; direction.setAttribute('aria-label', descending ? 'Show ascending order' : 'Show descending order');
    $('#benchmark-reset-sort').hidden = !rows.length || (sort === defaultSort && descending);
    $('#protocol-description').textContent = protocol === 'joint' ? 'One policy trained on all suites and evaluated across all suites.' : 'One policy trained per suite and evaluated on the corresponding suite.';
    const foot = $('#ranking-footnote');
    foot.hidden = !rows.length;
    foot.innerHTML = `<span>Default rank: 100-task average · Bold: best in column · —: not provided.${rows.some(row => !row.complete) ? ' Incomplete results are unranked.' : ''}</span>`;
    document.querySelectorAll('[data-protocol]').forEach(button => { const active = button.dataset.protocol === protocol; button.classList.toggle('active', active); button.setAttribute('aria-pressed', String(active)); });
    document.querySelectorAll('[data-results-tab]').forEach(button => { const active = button.dataset.resultsTab === split; button.classList.toggle('active', active); button.setAttribute('aria-pressed', String(active)); });
    if (preserveSortFocus) table.querySelector(`[data-sort="${sort}"]`)?.focus({ preventScroll: true });
  }

  function changeProtocol(value) { protocol = value; resetSort(); render(); $('.result-scroll').scrollLeft = 0; }
  document.querySelectorAll('[data-protocol]').forEach(button => button.addEventListener('click', () => changeProtocol(button.dataset.protocol)));
  document.querySelectorAll('[data-results-tab]').forEach(button => button.addEventListener('click', () => { split = button.dataset.resultsTab; resetSort(); render(); $('.result-scroll').scrollLeft = 0; }));
  search.addEventListener('input', () => render());
  $('#benchmark-rank-by').addEventListener('change', event => { sort = event.target.value; descending = true; render(); });
  $('#benchmark-sort-direction').addEventListener('click', () => { descending = !descending; render(); });
  $('#benchmark-reset-sort').addEventListener('click', () => { resetSort(); render({ preserveSortFocus: true }); });
  $('#benchmark-empty').addEventListener('click', event => { if (event.target.id === 'clear-benchmark-search') { search.value = ''; render(); search.focus(); } if (event.target.id === 'view-per-suite') { search.value = ''; changeProtocol('per-suite'); document.querySelector('[data-protocol="per-suite"]').focus(); } });
  table.addEventListener('click', event => {
    const button = event.target.closest('[data-sort]');
    if (button) { const keyboard = event.detail === 0; descending = sort === button.dataset.sort ? !descending : true; sort = button.dataset.sort; render({ preserveSortFocus: keyboard }); return; }
    const model = event.target.closest('[data-detail]');
    if (model) openDetails(displayedRows[Number(model.dataset.detail)], model);
  });
  function profileMarkup(row) {
    const columns = sourceFor().columns;
    const values = columns.map((_, i) => row.scores?.[i]);
    const n = columns.length, cx = 180, cy = 126, radius = 86;
    const point = (i, fraction) => [cx + radius * fraction * Math.sin(i * 2 * Math.PI / n), cy - radius * fraction * Math.cos(i * 2 * Math.PI / n)];
    const coords = (i, f) => point(i, f).map(v => v.toFixed(2)).join(',');
    const grid = [0.25, 0.5, 0.75, 1].map(f => `<polygon class="profile-grid" points="${columns.map((_, i) => coords(i, f)).join(' ')}"/>`).join('');
    const axes = columns.map((name, i) => {
      const [x, y] = point(i, 1.20); const dx = x - cx;
      return `<line class="profile-grid" x1="${cx}" y1="${cy}" x2="${point(i, 1)[0]}" y2="${point(i, 1)[1]}"/><text class="profile-label" x="${x}" y="${y + 3}" text-anchor="${Math.abs(dx) < 1 ? 'middle' : dx > 0 ? 'start' : 'end'}">${esc(name)}</text>`;
    }).join('');
    const ticks = [25, 50, 75, 100].map(v => `<text class="profile-tick" x="${cx + 4}" y="${cy - radius * v / 100 + 3}">${v}</text>`).join('');
    const polygon = n >= 3 && values.every(score) ? `<polygon class="profile-polygon" points="${values.map((v,i) => coords(i, v/100)).join(' ')}"/>` : '';
    const dots = values.map((v,i) => score(v) ? `<circle class="profile-dot" cx="${point(i, v/100)[0]}" cy="${point(i, v/100)[1]}" r="3"><title>${esc(columns[i])}: ${format(v)}%</title></circle>` : '').join('');
    return `<section class="model-profile" aria-label="${split === 'id' ? 'Capability' : 'Generalization'} profile"><div class="profile-heading"><div><h3>${split === 'id' ? 'Capability profile' : 'Generalization profile'}</h3><p>${split === 'id' ? 'Suite-level' : 'Distribution-shift-level'} success rate (%)</p></div><div class="profile-average"><strong>${format(row.reportedAverage)}${score(row.reportedAverage) ? '%' : ''}</strong><span>${esc(row.averageBasis || 'Reported')} average</span>${split === 'id' && score(row.suiteAverage) ? `<small class="suite-average">8-suite average: ${format(row.suiteAverage)}%</small>` : ''}</div></div>${n >= 3 ? `<svg class="profile-chart" viewBox="0 0 360 252" role="img" aria-label="Aggregate success rates on a fixed zero to 100 percent scale">${grid}${axes}${ticks}${polygon}${dots}</svg>` : ''}<div class="profile-values">${columns.map((name,i) => `<div><span>${esc(name)}</span><b>${format(values[i])}${score(values[i]) ? '%' : ''}</b></div>`).join('')}</div>${values.every(score) ? '' : '<p class="profile-note">Incomplete results: missing scores are not plotted as zero.</p>'}</section>`;
  }
  function openDetails(row, trigger) {
    if (!row) return;
    detailTrigger = trigger;
    $('#detail-title').innerHTML = modelName(row);
    const modelPaper = link(row.modelPaper || origin(row).modelPaper, 'Read paper');
    const links = [link(row.modelUrl, 'Model website'), link(row.paper === reportUrl ? null : row.paper, 'Evaluation report'), link(row.code, 'Code'), link(row.checkpoint, 'Checkpoint')].filter(Boolean);
    $('#detail-content').innerHTML = `${profileMarkup(row)}<dl>${modelPaper ? `<div><dt>Paper / technical report</dt><dd>${modelPaper}</dd></div>` : ''}<div><dt>${origin(row).kind === "implementation" ? "Implementation reference" : "Model origin"}</dt><dd>${esc(origin(row).fullName || origin(row).name || "Not provided")} ${link(origin(row).source, "Source")}</dd></div><div><dt>Contributor</dt><dd>${esc(team(row) || 'Not provided')}</dd></div><div><dt>Result date</dt><dd>${esc(dateText(row.date))}</dd></div><div><dt>Protocol</dt><dd>${protocolName(protocol)} · ${split === 'id' ? 'HUMANO (ID)' : 'HUMANO-Plus (OOD)'}</dd></div></dl><h3>Evaluation details</h3><p>${esc(row.details || 'No additional evaluation details provided.')}</p>${links.length ? `<div class="detail-links">${links.join('')}</div>` : ''}`;
    dialog.showModal();
  }
  $('#detail-close').addEventListener('click', () => dialog.close());
  dialog.addEventListener('click', event => { if (event.target === dialog) dialog.close(); });
  dialog.addEventListener('close', () => { if (detailTrigger?.isConnected) detailTrigger.focus(); });

  function renderUpdates() {
    const entries = [...updatesFeed].sort((a, b) => String(b.date).localeCompare(String(a.date)));
    const feed = $('#benchmark-updates');
    const hint = $('#updates-scroll-hint');
    const validSplits = update => [...new Set((update.splits || []).filter(value => ['id','ood'].includes(value)))];
    const targetExists = (update, value) => {
      const source = update.protocol === 'per-suite' ? (value === 'id' ? published.idResults : published.oodResults) : update.protocol === 'joint' ? benchmark.joint?.[value] : null;
      return !!update.model && !!source?.rows?.some(row => row.model === update.model);
    };
    const entry = (update, index) => {
      const splits = validSplits(update);
      const target = splits.find(value => targetExists(update, value));
      const title = target ? `<button class="update-model-link" data-update-model="${index}" data-update-split="${target}" type="button">${modelName(update)} ↗</button>` : `<strong>${esc(update.displayTitle || update.title || update.model || '')}</strong>`;
      const hasScores = splits.some(value => score(update.averages?.[value]));
      const tags = splits.map(value => {
        const name = value === 'id' ? 'HUMANO' : 'HUMANO-Plus';
        const average = update.averages?.[value];
        const content = `<i aria-hidden="true"></i>${name}${score(average) ? ` <b>${format(average)}%</b>` : ''}`;
        return targetExists(update, value) ? `<button class="update-split ${value}" type="button" data-update-model="${index}" data-update-split="${value}" aria-label="${esc(`View ${update.model} in ${name} leaderboard`)}">${content}</button>` : `<span class="update-split ${value}">${content}</span>`;
      });
      const meta = `${update.protocol ? `<span class="update-protocol">${esc(protocolName(update.protocol))}</span>` : ''}${hasScores ? '' : tags.join('')}${update.organization ? `<span class="update-team">${esc(update.organization)}</span>` : ''}`;
      return `<article class="benchmark-update"><time datetime="${esc(update.date)}">${esc(String(update.date || '').replaceAll('-', '.'))}</time><div class="update-content"><div class="update-title-line"><span class="update-type">${esc(updateType(update.type))}</span><span class="update-separator" aria-hidden="true">·</span>${title}${link(update.url === reportUrl ? null : update.url, 'Source')}</div>${hasScores ? `<div class="update-scores">${tags.join('')}</div>` : ''}${update.description ? `<p>${esc(update.description)}</p>` : ''}${meta ? `<div class="update-meta">${meta}</div>` : ''}</div></article>`;
    };
    feed.innerHTML = entries.length ? entries.map(entry).join('') : '<p class="updates-empty">No updates yet.</p>';
    feed.scrollTop = 0;
    function syncHint() {
      const overflow = feed.scrollHeight > feed.clientHeight + 1;
      feed.tabIndex = overflow ? 0 : -1;
      hint.hidden = !overflow;
      if (overflow) hint.textContent = feed.scrollTop + feed.clientHeight >= feed.scrollHeight - 2 ? 'Scroll for newer updates ↑' : 'Scroll for earlier updates ↓';
    }
    feed.addEventListener('scroll', syncHint, {passive:true});
    if ('ResizeObserver' in window) new ResizeObserver(syncHint).observe(feed);
    window.addEventListener('resize', syncHint, {passive:true});
    syncHint();
    feed.onclick = event => {
      const button = event.target.closest('[data-update-model]'); if (!button) return;
      const update = entries[Number(button.dataset.updateModel)];
      protocol = update.protocol; split = button.dataset.updateSplit; search.value = ''; resetSort(); render();
      const index = displayedRows.findIndex(row => row.model === update.model);
      const modelButton = index >= 0 ? table.querySelector(`[data-detail="${index}"]`) : null;
      $('#leaderboard').scrollIntoView({block:'start'});
      if (modelButton) { modelButton.closest('tr').classList.add('update-target'); modelButton.focus({preventScroll:true}); modelButton.scrollIntoView({block:'nearest',inline:'nearest'}); }
    };
  }
  const menu = $('#mobile-menu');
  menu.addEventListener('click', () => { const opened = $('.main-nav').classList.toggle('is-open'); menu.setAttribute('aria-expanded', String(opened)); menu.setAttribute('aria-label', opened ? 'Close navigation' : 'Open navigation'); });
  render();
  renderUpdates();
})();
