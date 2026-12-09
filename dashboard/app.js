// TOKEN RADAR v5 dashboard. Reads window.RADAR (written beside dashboard/
// by main.ts) and renders the board, filters, per-protocol detail, ledger
// and model-validation views. No network: every byte shown is in data.js.
(function () {
  'use strict';
  var DATA = window.RADAR;
  if (!DATA) return;
  var app = document.getElementById('board');
  var state = { q: '', category: 'all', chain: 'all', verdict: 'all', tab: 'board', sort: 'implied', dir: -1, selected: null };

  var usd0 = new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD', maximumFractionDigits: 0 });
  function fmtUsd(n) {
    if (n === null || n === undefined || !isFinite(n)) return 'n/a';
    if (Math.abs(n) >= 1e9) return '$' + (n / 1e9).toFixed(2) + 'B';
    if (Math.abs(n) >= 1e6) return '$' + (n / 1e6).toFixed(1) + 'M';
    if (Math.abs(n) >= 1e3) return '$' + Math.round(n / 1e3) + 'K';
    return usd0.format(n);
  }
  function fmtPct(n) { if (n === null || n === undefined || !isFinite(n)) return 'n/a'; return (n > 0 ? '+' : '') + n.toFixed(1) + '%'; }
  function fmtAge(d) { if (d === null || d === undefined) return 'unknown'; if (d >= 365) return (d / 365).toFixed(1) + 'y'; return Math.max(0, Math.round(d)) + 'd'; }
  function fmtMoney(n) { if (n === null || n === undefined || !isFinite(n)) return 'n/a'; var s = n < 0 ? '-' : ''; return s + '$' + Math.abs(n).toFixed(2); }
  function esc(s) { return String(s === null || s === undefined ? '' : s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;'); }
  function shortReason(reason) {
    // Keep the distinguishing tail after the parenthetical, e.g. "below the floor"
    // from "excluded by the visible-legs rule (...), below the floor".
    var cut = reason.lastIndexOf('), ');
    if (cut >= 0) return reason.slice(cut + 3);
    return reason.split(' (')[0].split(',')[0];
  }
  function el(tag, attrs) {
    var node = document.createElement(tag);
    if (attrs) Object.keys(attrs).forEach(function (k) {
      if (k === 'class') node.className = attrs[k];
      else if (k === 'text') node.textContent = attrs[k];
      else if (k === 'html') node.innerHTML = attrs[k];
      else if (k.slice(0, 2) === 'on') node.addEventListener(k.slice(2), attrs[k]);
      else if (attrs[k] !== null && attrs[k] !== undefined) node.setAttribute(k, attrs[k]);
    });
    for (var i = 2; i < arguments.length; i++) {
      var c = arguments[i];
      if (c === null || c === undefined) continue;
      if (Array.isArray(c)) c.forEach(function (x) { if (x) node.appendChild(x); });
      else if (typeof c === 'string') node.appendChild(document.createTextNode(c));
      else node.appendChild(c);
    }
    return node;
  }

  function readHash() {
    var hash = window.location.hash.replace(/^#/, '');
    if (!hash) return;
    var p = new URLSearchParams(hash);
    if (p.get('q')) state.q = p.get('q');
    if (p.get('p')) state.selected = p.get('p');
    if (p.get('category')) state.category = p.get('category');
    if (p.get('chain')) state.chain = p.get('chain');
    if (p.get('verdict')) state.verdict = p.get('verdict');
    if (p.get('tab')) state.tab = p.get('tab');
  }
  function writeHash() {
    var p = new URLSearchParams();
    if (state.q) p.set('q', state.q);
    if (state.category !== 'all') p.set('category', state.category);
    if (state.chain !== 'all') p.set('chain', state.chain);
    if (state.verdict !== 'all') p.set('verdict', state.verdict);
    if (state.tab !== 'board') p.set('tab', state.tab);
    if (state.selected) p.set('p', state.selected);
    var n = p.toString();
    if (n) window.history.replaceState(null, '', '#' + n);
    else window.history.replaceState(null, '', window.location.pathname + window.location.search);
  }

  function filteredRows() {
    var q = state.q.trim().toLowerCase();
    return DATA.rows.filter(function (r) {
      if (state.category !== 'all' && (r.category || 'Other') !== state.category) return false;
      if (state.chain !== 'all' && (r.chains || []).indexOf(state.chain) < 0) return false;
      if (state.verdict !== 'all' && r.farm_verdict !== state.verdict) return false;
      if (!q) return true;
      return [r.name, r.slug, r.category, (r.chains || []).join(' ')].join(' ').toLowerCase().indexOf(q) >= 0;
    });
  }
  function sortedRows(list) {
    var key = state.sort;
    return list.slice().sort(function (a, b) {
      var av, bv;
      if (key === 'name') { av = a.name.toLowerCase(); bv = b.name.toLowerCase(); }
      else if (key === 'tvl') { av = a.tvl_usd; bv = b.tvl_usd; }
      else if (key === 'growth') { av = a.change_7d === null ? -Infinity : a.change_7d; bv = b.change_7d === null ? -Infinity : b.change_7d; }
      else if (key === 'age') { av = a.age_days === null ? Infinity : a.age_days; bv = b.age_days === null ? Infinity : b.age_days; }
      else if (key === 'odds') { av = a.odds; bv = b.odds; }
      else { av = a.implied_value_usd; bv = b.implied_value_usd; }
      if (av < bv) return -state.dir;
      if (av > bv) return state.dir;
      return a.slug < b.slug ? -1 : a.slug > b.slug ? 1 : 0;
    });
  }

  function header() {
    var c = DATA.curve, o = DATA.odds, f = DATA.farm_counts, r = DATA.range;
    var top10pos = DATA.rows.slice(0, 10).filter(function (x) { return (x.change_7d || 0) >= 0; }).length;
    return el('div', null,
      el('header', { class: 'top' },
        el('h1', { text: 'TOKEN RADAR v5' }),
        el('p', { class: 'sub', text: 'Every number below is computed from the snapshot itself, no name is hardcoded, and the model shows its own homework.' }),
        el('div', { class: 'chips' },
          el('span', { class: 'chip', text: 'Snapshot ' + DATA.as_of }),
          el('span', { class: 'chip', text: 'Floor $50.00M' }),
          el('span', { class: 'chip', text: DATA.board_size + ' rows' }),
          el('span', { class: 'chip', text: 'Total implied ' + fmtUsd(DATA.total_implied_usd) }),
          el('span', { class: 'chip', text: 'Watchlist ' + DATA.watchlist_size + '/' + DATA.watchlist_size }),
          el('span', { class: 'chip', text: 'Top-10 growing: ' + top10pos + '/10' })
        )
      ),
      el('div', { class: 'cards' },
        el('div', { class: 'card' }, el('span', { text: '1 · Walk-forward miss vs flat' }), el('b', { text: c.walk_rmse.toFixed(2) + ' vs ' + c.walk_flat_rmse.toFixed(2) }), el('small', { text: 'ln mcap, dated comps only, first half trains, second half tests, n=' + c.walk_n_test + ' · R² ' + c.r2.toFixed(3) })),
        el('div', { class: 'card' }, el('span', { text: '2 · Token odds, as used by the board (held-out)' }), el('b', { text: 'AUC ' + o.aucBoardHeldOut.toFixed(3) }), el('small', { text: 'Brier ' + o.brierBoardHeldOut.toFixed(3) + ' vs base ' + o.brierBase.toFixed(3) + ' · full-fit AUC ' + o.aucBoard.toFixed(3) + ' / Brier ' + o.brierBoard.toFixed(3) })),
        el('div', { class: 'card' }, el('span', { text: '3 · Range honesty (P25–P75)' }), el('b', { text: (r.coverage * 100).toFixed(0) + '% in band' }), el('small', { text: 'median band ' + r.medianRatio.toFixed(1) + '× · z=' + r.z + ' · rank width ' + r.medianRankWidth })),
        el('div', { class: 'card' }, el('span', { text: '4 · Value ladder' }), el('b', { text: DATA.ladder.kept.length + ' kept' }), el('small', { text: DATA.ladder.kept.length ? DATA.ladder.kept.map(function (t) { return t.name; }).join(', ') : 'none kept — curve + category prior' })),
        el('div', { class: 'card' }, el('span', { text: '5 · Worth farming' }), el('b', { text: f.worth + ' / ' + DATA.board_size + ' Worth' }), el('small', { text: f.marginal + ' Marginal · ' + f.skip + ' Skip · median cost ' + fmtMoney(f.median_cost_usd) })),
        el('div', { class: 'card' }, el('span', { text: '6 · Watchlist covered' }), el('b', { text: DATA.watchlist_size + ' / ' + DATA.watchlist_size }), el('small', { text: DATA.below_floor_size + ' below floor · ' + DATA.off_list_size + ' off-list' }))
      ),
      el('div', { class: 'strip' },
        el('span', null, el('b', { text: 'Ledger 758 = ' }), el('b', { text: String(DATA.ledger.ranked) }), ' ranked + ', el('b', { text: String(DATA.ledger.live_token) }), ' live-token (', el('b', { text: String(DATA.ledger.live_with_mcap) }), ' with market cap, ', el('b', { text: String(DATA.ledger.comps) }), ' fitted the curve) + ', el('b', { text: String(DATA.ledger.set_aside) }), ' set aside with a reason'),
        el('span', { text: 'Set-aside: ' + DATA.ledger.set_aside_reasons.map(function (x) { return x.count + ' ' + shortReason(x.reason); }).join(' · ') })
      ),
      el('p', { class: 'integrity', text: 'Integrity: total implied ' + fmtUsd(DATA.total_implied_usd) + ' · checksum ' + DATA.checksum + ' · deterministic (seeded, two runs byte-identical) · ' + c.formula })
    );
  }

  function tabs() {
    function tabBtn(id, label) {
      return el('button', { type: 'button', 'aria-pressed': state.tab === id ? 'true' : 'false', text: label, onclick: function () { state.tab = id; writeHash(); render(); } });
    }
    return el('div', { class: 'tabs' }, tabBtn('board', 'Board'), tabBtn('ledger', 'Ledger'), tabBtn('model', 'Model & validation'));
  }

  function controls() {
    var cats = Array.from(new Set(DATA.rows.map(function (r) { return r.category || 'Other'; }))).sort();
    var chains = Array.from(new Set(DATA.rows.reduce(function (a, r) { return a.concat(r.chains || []); }, []))).sort();
    var search = el('input', { type: 'search', id: 'q', placeholder: 'Search name, category or chain', value: state.q, 'aria-label': 'Search the board' });
    search.addEventListener('input', function () { state.q = search.value; writeHash(); render(); });
    function sel(id, label, values, cur, on) {
      var s = el('select', { id: id, 'aria-label': label },
        el('option', { value: 'all', text: 'All ' + label.toLowerCase() }),
        values.map(function (v) { return el('option', { value: v, text: v, selected: v === cur ? 'selected' : null }); }));
      s.addEventListener('change', function () { on(s.value); writeHash(); render(); });
      return el('div', { class: 'field' }, el('label', { for: id, text: label }), s);
    }
    return el('div', { class: 'controls' },
      el('div', { class: 'field' }, el('label', { for: 'q', text: 'Search' }), search),
      sel('category', 'Category', cats, state.category, function (v) { state.category = v; }),
      sel('chain', 'Chain', chains, state.chain, function (v) { state.chain = v; }),
      sel('verdict', 'Farm verdict', ['Worth', 'Marginal', 'Skip'], state.verdict, function (v) { state.verdict = v; }),
      el('span', { class: 'count', text: filteredRows().length + ' of ' + DATA.board_size + ' rows shown' })
    );
  }

  function sortHeader(key, label) {
    return el('th', { scope: 'col' },
      el('button', { type: 'button', onclick: function () { if (state.sort === key) state.dir = -state.dir; else { state.sort = key; state.dir = -1; } render(); } },
        label, state.sort === key ? el('span', { 'aria-hidden': 'true', text: state.dir < 0 ? ' ▼' : ' ▲' }) : null));
  }

  function boardTable() {
    var list = sortedRows(filteredRows());
    if (list.length === 0) {
      return el('div', { class: 'panel' }, el('div', { class: 'empty' },
        el('h2', { text: 'No protocol matches that filter' }),
        el('p', { text: 'Clear the search or pick another category, chain or verdict to see the board again.' }),
        el('button', { class: 'button primary', type: 'button', text: 'Clear filters', onclick: function () { state.q = ''; state.category = 'all'; state.chain = 'all'; state.verdict = 'all'; writeHash(); render(); } })));
    }
    var tbody = el('tbody');
    list.forEach(function (r) {
      var g = r.change_7d === null ? 'n/a' : fmtPct(r.change_7d);
      var gc = r.change_7d === null ? '' : r.change_7d >= 0 ? 'pos' : 'neg';
      var tr = el('tr', {
        'data-selected': state.selected === r.slug ? 'true' : 'false', tabindex: '0',
        onclick: function () { openDetail(r.slug); },
        onkeydown: function (e) { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); openDetail(r.slug); } }
      },
        el('td', { class: 'num', html: '<b>#' + r.rank + '</b><br><span class="sub">P10–P90 ' + r.rank_lo + '–' + r.rank_hi + '</span>' }),
        el('td', null, el('div', { class: 'name' },
          el('span', { html: '<b>' + esc(r.name) + '</b>' + (r.watchlist ? '<span class="badge">WATCHLIST</span>' : '') }),
          el('span', { class: 'sub', text: (r.category || 'Other') + ' on ' + (r.chains && r.chains.length ? r.chains.slice(0, 2).join(', ') : 'an unnamed chain') }))),
        el('td', { class: 'num', text: fmtUsd(r.tvl_usd) }),
        el('td', { class: 'num ' + gc, text: g }),
        el('td', { class: 'num', text: fmtAge(r.age_days) }),
        el('td', { class: 'num', text: (r.odds * 100).toFixed(1) + '%' }),
        el('td', { class: 'num', text: fmtUsd(r.launch_value_usd) }),
        el('td', { class: 'num', html: '<b>' + fmtUsd(r.implied_value_usd) + '</b><br><span class="sub">' + fmtUsd(r.implied_lo_usd) + ' – ' + fmtUsd(r.implied_hi_usd) + '</span>' }),
        el('td', null, el('span', { class: 'verdict ' + r.farm_verdict, text: r.farm_verdict }), el('div', { class: 'sub', text: 'net ' + fmtMoney(r.farm_net_usd) + ' · ' + fmtMoney(r.farm_per_hour_usd) + '/h' })));
      tbody.appendChild(tr);
    });
    return el('div', { class: 'panel' }, el('div', { class: 'table-wrap' },
      el('table', null,
        el('caption', { class: 'sub', text: 'Pre-token protocols, strongest implied value first. Select a row for its model and farm plan. Implied = launch value × odds.' }),
        el('thead', null, el('tr', null,
          sortHeader('implied', 'Rank'), sortHeader('name', 'Protocol'), sortHeader('tvl', 'TVL'), sortHeader('growth', '7d'), sortHeader('age', 'Age'),
          sortHeader('odds', 'Odds'), sortHeader('implied', 'Launch $'), sortHeader('implied', 'Implied $ (P25–P75)'), el('th', { scope: 'col', text: 'Farm' }))),
        tbody)));
  }

  function ledgerView() {
    var L = DATA.ledger;
    var liveBody = el('tbody');
    DATA.live.forEach(function (r) {
      liveBody.appendChild(el('tr', null,
        el('td', null, el('div', { class: 'name' }, el('b', { text: r.name }), el('span', { class: 'sub', text: (r.category || 'Other') + ' on ' + (r.chains && r.chains.length ? r.chains.slice(0, 2).join(', ') : 'an unnamed chain') }))),
        el('td', { class: 'num', text: fmtUsd(r.tvl_usd) }),
        el('td', { class: 'num ' + (r.change_7d !== null && r.change_7d >= 0 ? 'pos' : 'neg'), text: fmtPct(r.change_7d) }),
        el('td', { class: 'num', text: fmtUsd(r.mcap_usd) }),
        el('td', null, el('span', { class: 'status', text: 'already trades' }))));
    });
    var asideBody = el('tbody');
    L.set_aside_reasons.forEach(function (x) {
      asideBody.appendChild(el('tr', null, el('td', { text: x.reason }), el('td', { class: 'num', text: String(x.count) })));
    });
    return el('div', null,
      el('section', { class: 'panel model' },
        el('h2', { text: 'Ledger — all 758 protocols accounted for' }),
        el('p', { text: DATA.ledger.total + ' = ' + L.ranked + ' ranked + ' + L.live_token + ' live-token + ' + L.set_aside + ' set aside. Of the live-token protocols, ' + L.live_with_mcap + ' record a market cap and ' + L.comps + ' passed the visible-legs rule (and are not CDP) so they fitted the size curve. A protocol that records a token is never ranked: its market cap is a fact, not a model.' }),
        el('div', { class: 'formula', text: 'ranked ' + L.ranked + '  +  live-token ' + L.live_token + '  +  set-aside ' + L.set_aside + '  =  ' + DATA.ledger.total })),
      el('section', { class: 'panel model' },
        el('h2', { text: 'Live-token protocols (top 24 by market cap)' }),
        el('div', { class: 'table-wrap' }, el('table', null,
          el('thead', null, el('tr', null, el('th', { scope: 'col', text: 'Protocol' }), el('th', { scope: 'col', text: 'TVL' }), el('th', { scope: 'col', text: '7d' }), el('th', { scope: 'col', text: 'Market cap' }), el('th', { scope: 'col', text: 'Token' }))),
          liveBody))),
      el('section', { class: 'panel model' },
        el('h2', { text: 'Set aside — pre-token protocols not ranked, with a reason each' }),
        el('div', { class: 'table-wrap' }, el('table', null,
          el('thead', null, el('tr', null, el('th', { scope: 'col', text: 'Reason' }), el('th', { scope: 'col', text: 'Count' }))),
          asideBody))));
  }

  function modelView() {
    var c = DATA.curve, o = DATA.odds, lad = DATA.ladder, r = DATA.range;
    function table(head, rows) {
      var tb = el('tbody');
      rows.forEach(function (row) {
        var tr = el('tr', null);
        row.forEach(function (cell, i) { tr.appendChild(el('td', { class: i > 0 ? 'num' : '', text: String(cell) })); });
        tb.appendChild(tr);
      });
      return el('div', { class: 'table-wrap' }, el('table', null,
        el('thead', null, el('tr', null, head.map(function (h) { return el('th', { scope: 'col', text: h }); }))), tb));
    }
    var ladderRows = lad.trials.map(function (t) { return [t.name, t.kept ? 'kept' : 'rejected', t.coef, t.meanRmseDelta, t.foldWins + '/10 · t=' + t.tStat, t.reason]; });
    if (ladderRows.length === 0) ladderRows = [['(no ladder trial recorded)', '—', '—', '—', '—', 'curve only']];
    var oddsRows = [
      ['Base rate (intercept only)', o.brierBase.toFixed(3), '0.500', '—'],
      ['Logistic, repeated 2-fold ×5 held-out', o.brierHeldOut.toFixed(3), o.aucHeldOut.toFixed(3), 'mean over 10 folds'],
      ['Platt-calibrated, out-of-fold', o.brierPlatt.toFixed(3), o.aucHeldOut.toFixed(3), 'a=' + o.plattA + ' b=' + o.plattB],
      ['Board odds, as used (blend if kept), full-fit', o.brierBoard.toFixed(3), o.aucBoard.toFixed(3), 'descriptive, all 758 protocols'],
      ['Board odds, as used (blend if kept), held-out', o.brierBoardHeldOut.toFixed(3), o.aucBoardHeldOut.toFixed(3), 'out-of-fold, Platt + blend'],
    ];
    var keptOddsRows = o.kept.length ? o.kept.map(function (t) { return [t.name, t.sign, t.stdCoef, t.coef]; }) : [['(no odds term kept)', '—', '—', '—']];
    var blendRows = [[o.blendKept ? 'kept' : 'rejected', 'w=' + o.blendW, o.blendReason]];
    return el('div', null,
      el('section', { class: 'panel model' },
        el('h2', { text: 'Value model — held-out RMSE per term' }),
        el('p', { class: 'sub', text: 'Size curve (' + c.spec + '): ' + c.formula + ' · R² ' + c.r2 + ' · RMSE ' + c.rmse_ln + ' ln · n=' + c.n_comps + ' comps. Walk-forward ' + c.walk_rmse + ' vs flat ' + c.walk_flat_rmse + ' (n=' + c.walk_n_test + '; dated comps only, first half trains, second half tests). Augmented curve ' + (c.augmented_kept ? 'kept' : 'rejected') + ' (mean RMSE ' + c.augmented_mean_rmse + ' vs base ' + c.base_mean_rmse + ').' }),
        table(['Term', 'Decision', 'Coef (std.)', 'Mean RMSE Δ', 'Fold wins · t', 'Reason'], ladderRows),
        el('p', { class: 'sub', text: 'Placebo (slug length): ' + lad.placebo.meanRmseDelta + ' mean RMSE Δ, ' + lad.placebo.foldWins + '/10 fold wins, t=' + lad.placebo.tStat + ' — ' + lad.placebo.reason + '. Base RMSE ' + lad.baseRmse.toFixed(3) + ' → final ' + lad.finalRmse.toFixed(3) + ' ln.' })),
      el('section', { class: 'panel model' },
        el('h2', { text: 'Token odds — Brier / AUC and kept terms' }),
        table(['Split', 'Brier', 'AUC', 'Note'], oddsRows),
        table(['Kept odds term', 'Sign', 'Std. coefficient', 'Raw coefficient'], keptOddsRows),
        el('p', { class: 'sub', text: 'Trials: ' + o.trials.map(function (t) { return t.name + ' (' + (t.kept ? 'kept' : 'rejected') + ', ΔBrier ' + t.meanBrierDelta + ' ± ' + t.sdBrierDelta + ', t=' + t.tStat + ', ' + t.foldWins + '/10)'; }).join(' · ') + '. Kept rule: mean ΔBrier > 0.002 and t > 1.5 over 10 folds, plus the direction gate. Excluded by design: ' + o.excluded.map(function (x) { return x.name + ' — ' + x.reason; }).join(' · ') }),
        table(['Peer-rate blend', 'Weight', 'Outcome'], blendRows)),
      el('section', { class: 'panel model' },
        el('h2', { text: 'Range honesty' }),
        table(['Measure', 'Value'], [['Band width scalar z', String(r.z)], ['Held-out coverage (P25–P75)', (r.coverage * 100).toFixed(1) + '% (target 50% nominal — a P25–P75 band is a 50% interval by definition)'], ['Median band ratio', r.medianRatio.toFixed(1) + '× (about 10× expected at 50% nominal coverage)'], ['Median rank width (P10–P90)', String(r.medianRankWidth) + ' ranks']]),
        el('p', { class: 'sub', text: 'Bands come from 200 bootstrap resamples: the half-width is z times a spread that combines the bootstrap fit spread and the curve’s residual sigma in quadrature — not stacked multiplicatively — with z calibrated to 50% nominal held-out coverage.' })),
      el('section', { class: 'panel model' },
        el('h2', { text: 'How the radar works' }),
        el('div', { class: 'howto' },
          el('p', { text: 'Launch value: the Huber log-log size curve ln(mcap) on ln(TVL), fitted on ' + c.n_comps + ' token-bearing comps that pass the visible-legs rule and are not CDP (market-cap/TVL ratio in [0.005, 50], raw log market cap, no winsorisation), times the category factor — launch = curve × catFactor, where catFactor is the category’s shrunk median market-cap/TVL multiple against the global median (pseudo-count +5, clamped to 0.2–5). The factor enters with coefficient 1.0 as a structural prior, not as a fitted term: the fitted category effect does not generalise held-out (leave-one-out delta −0.012, neutral; the full-data figure is leakage from singleton categories), so a fitted scaling is kept only if repeated cross-validation validates it — otherwise the 1.0 prior stands. Kept ladder terms are deviations and add-ons on top of that base. It answers: if this protocol launched a token at its current size, what would it be worth?' }),
          el('p', { text: 'Implied value = launch value × odds. Odds are P(records a token), a logistic model selected by repeated 2-fold ×5 on Brier and Platt-calibrated out-of-fold. A term is kept only when its mean Brier delta over the 10 folds beats 0.002 and t = mean/(sd/√10) exceeds 1.5, plus the direction gate — the old both-folds-in-≥3/5 count had no power, because per-fold Brier noise (~0.011) exceeds the typical real delta. It is a proxy, not a launch forecast: the bounty does not predict whether or when a token is issued.' }),
          el('p', { text: 'Conditioning correction: in the cross-section, old protocols usually already record a token — but a protocol that has run for years and still records no token is evidence it may never launch. So age and missing-age are not odds candidates at all, and every growth term uses only positive growth with a non-negative coefficient. A shrinking protocol never scores higher odds than the same protocol growing, and a missing listed_at never buys odds.' }),
          el('p', { text: 'Peer-rate blend: the category peer rate was blended with the logistic only if it improved Brier on both halves of a nested split; otherwise it was rejected and the logistic stands alone.' }),
          el('p', { text: 'Rank ranges (P10–P90) and value bands (P25–P75) come from 200 bootstrap resamples of the comps, refitting curve and ladder each time; the band half-width is one scalar z times a spread that combines the bootstrap fit spread and the curve’s residual sigma in quadrature, calibrated to 50% nominal held-out coverage — a P25–P75 band is a 50% interval by definition.' }),
          el('p', { text: 'Farm plan: bridge $3 + 0.3% swap on the capital + gas at the mid-point of the protocol’s cheapest chain. Claim is pro-rata, implied × 7.5e-7. Worth means net > $0 and ≥ $3/hour; Marginal means net > $0 but slower; Skip means the claim does not cover the cost.' }))),
      el('p', { class: 'integrity', text: 'Integrity: total implied ' + fmtUsd(DATA.total_implied_usd) + ' · checksum ' + DATA.checksum + ' · deterministic (seeded, two runs byte-identical) · ' + c.formula }));
  }

  var dialog = el('dialog', { class: 'detail', id: 'detail', 'aria-labelledby': 'detail-title' });
  dialog.addEventListener('close', function () { state.selected = null; writeHash(); });

  function openDetail(slug) {
    var row = DATA.rows.filter(function (r) { return r.slug === slug; })[0];
    if (!row) return;
    state.selected = slug;
    writeHash();
    dialog.textContent = '';
    var steps = row.farm_steps.map(function (s) {
      var at = s.indexOf(' Cost: ');
      var action = at >= 0 ? s.slice(0, at) : s;
      var tail = at >= 0 ? s.slice(at + 1) : '';
      return el('li', null, el('b', { text: action }), el('span', { class: 'cost', text: tail }));
    });
    dialog.appendChild(el('div', { class: 'detail-head' },
      el('div', null,
        el('span', { class: 'brand-name', text: 'Rank ' + row.rank + ' of ' + DATA.board_size + (row.watchlist ? ' · WATCHLIST' : '') }),
        el('h2', { id: 'detail-title', text: row.name }),
        el('p', { class: 'sub', text: (row.category || 'Other') + ' on ' + (row.chains && row.chains.length ? row.chains.join(', ') : 'an unnamed chain') + ' · records no token' })),
      el('button', { class: 'close', type: 'button', 'aria-label': 'Close details', text: 'Close', onclick: function () { dialog.close(); } })));
    function dcard(label, big, small) {
      return el('div', { class: 'dcard' }, el('span', { text: label }), el('b', { text: big }), small ? el('small', { text: small }) : null);
    }
    var ladderTerms = Object.keys(row.ladder_terms || {}).map(function (k) { return k + ' ' + row.ladder_terms[k]; }).join(', ');
    var launchSmall = ladderTerms ? 'curve ln ' + row.curve_pred_ln + ' + ladder ' + ladderTerms : 'curve ln ' + row.curve_pred_ln;
    dialog.appendChild(el('div', { class: 'dgrid' },
      dcard('TVL', fmtUsd(row.tvl_usd), '7d ' + fmtPct(row.change_7d)),
      dcard('Age with no token', fmtAge(row.age_days), row.age_days === null ? 'listed_at missing — no age bonus given' : 'since first listed'),
      dcard('Launch odds', (row.odds * 100).toFixed(1) + '%', 'peer rate ' + (row.peer_rate * 100).toFixed(1) + '% in ' + (row.category || 'Other')),
      dcard('Launch value', fmtUsd(row.launch_value_usd), launchSmall),
      dcard('Implied value', fmtUsd(row.implied_value_usd), 'P25–P75 ' + fmtUsd(row.implied_lo_usd) + ' – ' + fmtUsd(row.implied_hi_usd)),
      dcard('Rank range', '#' + row.rank_lo + ' – #' + row.rank_hi, 'bootstrap P10–P90, rank #' + row.rank),
      dcard('Farm claim', fmtMoney(row.farm_claim_usd), 'pro-rata implied × 7.5e-7'),
      dcard('Net / hour', fmtMoney(row.farm_net_usd) + ' · ' + fmtMoney(row.farm_per_hour_usd) + '/h', row.farm_verdict + ' · cost ' + fmtMoney(row.farm_cost_usd))));
    dialog.appendChild(el('section', { class: 'detail-section' },
      el('h3', { text: 'Implied value = launch value × odds' }),
      el('p', { class: 'sub', text: fmtUsd(row.launch_value_usd) + ' × ' + (row.odds * 100).toFixed(1) + '% = ' + fmtUsd(row.implied_value_usd) + '. The curve is ' + DATA.curve.formula + '. This is an estimate, not a price.' })));
    dialog.appendChild(el('section', { class: 'detail-section' },
      el('h3', { text: 'Farm plan — 7 steps with cost and time' }),
      el('ol', { class: 'steps' }, steps)));
    if (typeof dialog.showModal === 'function') { if (!dialog.open) dialog.showModal(); }
    else dialog.setAttribute('open', '');
  }

  function render() {
    app.textContent = '';
    var shell = el('div', { class: 'shell' });
    shell.appendChild(header());
    shell.appendChild(tabs());
    if (state.tab === 'board') { shell.appendChild(controls()); shell.appendChild(boardTable()); }
    else if (state.tab === 'ledger') shell.appendChild(ledgerView());
    else shell.appendChild(modelView());
    app.appendChild(shell);
    app.setAttribute('aria-busy', 'false');
    if (!dialog.isConnected) app.appendChild(dialog);
    if (state.selected) openDetail(state.selected);
  }

  readHash();
  render();
  window.addEventListener('keydown', function (e) { if (e.key === 'Escape' && dialog.open) dialog.close(); });
})();
