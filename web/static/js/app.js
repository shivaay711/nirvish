const $ = id => document.getElementById(id);

let pending = null;      // {file} or {sample}
let lastBlob = null;     // for the occlusion call

// --- theme -----------------------------------------------------------------
const saved = matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
document.documentElement.dataset.theme = saved;
$('theme').onclick = () => {
  const r = document.documentElement;
  r.dataset.theme = r.dataset.theme === 'dark' ? 'light' : 'dark';
  if (!$('view-evidence').hidden) loadEvidence(true);
};

// --- tabs ------------------------------------------------------------------
function show(which) {
  const t = which === 'triage';
  $('view-triage').hidden = !t;
  $('view-evidence').hidden = t;
  $('tab-triage').ariaSelected = t;
  $('tab-evidence').ariaSelected = !t;
  if (!t) loadEvidence();
}
$('tab-triage').onclick = () => show('triage');
$('tab-evidence').onclick = () => show('evidence');

// --- input -----------------------------------------------------------------
fetch('/api/samples').then(r => r.json()).then(d => {
  (d.samples || []).forEach(s => {
    const b = document.createElement('button');
    b.className = 'chip';
    b.textContent = s.label;
    b.onclick = () => {
      document.querySelectorAll('.chip').forEach(c => c.ariaPressed = 'false');
      b.ariaPressed = 'true';
      pending = { sample: s.file };
      lastBlob = null;
      $('preview').src = `/static/samples/${s.file}`;
      $('preview').hidden = false;
      $('noimg').hidden = true;
      $('run').disabled = false;
    };
    $('samples').appendChild(b);
  });
});

$('drop').onclick = () => $('file').click();
$('drop').ondragover = e => { e.preventDefault(); $('drop').classList.add('over'); };
$('drop').ondragleave = () => $('drop').classList.remove('over');
$('drop').ondrop = e => {
  e.preventDefault();
  $('drop').classList.remove('over');
  if (e.dataTransfer.files[0]) useFile(e.dataTransfer.files[0]);
};
$('file').onchange = e => e.target.files[0] && useFile(e.target.files[0]);

function useFile(f) {
  document.querySelectorAll('.chip').forEach(c => c.ariaPressed = 'false');
  pending = { file: f };
  lastBlob = f;
  $('preview').src = URL.createObjectURL(f);
  $('preview').hidden = false;
  $('noimg').hidden = true;
  $('run').disabled = false;
}

// --- analyse ---------------------------------------------------------------
$('run').onclick = async () => {
  if (!pending) return;
  const [lat, lon] = ($('loc').value || ',').split(',');
  $('run').disabled = true;
  $('status').innerHTML = '<span class="spinner"></span> extracting features…';

  try {
    let res;
    if (pending.file) {
      const fd = new FormData();
      fd.append('image', pending.file);
      if (lat) { fd.append('lat', lat); fd.append('lon', lon); }
      res = await fetch('/api/analyze', { method: 'POST', body: fd });
    } else {
      res = await fetch('/api/analyze_sample', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ file: pending.sample, lat: lat || null, lon: lon || null })
      });
    }
    const d = await res.json();
    if (!res.ok) throw new Error(d.error || 'failed');
    render(d);
    $('status').textContent = '';
  } catch (err) {
    $('status').textContent = 'Error: ' + err.message;
  }
  $('run').disabled = false;
};

const VERDICT = {
  venomous: ['critical', 'Venomous — get to antivenom now'],
  uncertain: ['uncertain', 'Not confident — assume venomous'],
  non_venomous: ['clear', 'Envenoming unlikely — still get checked']
};

function render(d) {
  $('result').hidden = false;
  if (d.preview) { $('preview').src = d.preview; $('preview').hidden = false; $('noimg').hidden = true; }

  const [cls, title] = VERDICT[d.decision];
  $('verdict').className = 'verdict ' + cls;
  $('verdict').innerHTML = `<div><strong>${title}</strong><span>${d.action}</span></div>`;

  const p = d.p_venomous, b = d.model.abstain_band;
  $('marker').style.left = `calc(${(p * 100).toFixed(1)}% - 1.5px)`;
  $('shade').style.left = `${b.low * 100}%`;
  $('shade').style.width = `${Math.max(0, (b.high - b.low) * 100)}%`;
  $('bandLabel').textContent = b.high > b.low
    ? `abstain band ${b.low.toFixed(2)}–${b.high.toFixed(2)}`
    : `decision threshold ${b.low.toFixed(2)}`;
  $('bandNote').textContent = b.high > b.low
    ? 'Inside the shaded band the model declines to answer and defaults to treating the bite as venomous.'
    : 'At the cost-optimal operating point the model does not abstain — it answers on every case.';

  $('pv').textContent = p.toFixed(3);
  $('syn').textContent = d.syndrome;
  $('ms').textContent = d.model.inference_ms + ' ms';
  $('synBasis').textContent = 'Basis: ' + d.syndrome_basis;

  $('aidDo').innerHTML = d.first_aid_do.map(t => `<li>${t}</li>`).join('');
  $('aidNot').innerHTML = d.first_aid_do_not.map(t => `<li>${t}</li>`).join('');
  $('healerWarn').textContent = d.warning;
  $('disclaimer').textContent = d.disclaimer;

  const rows = (d.facilities || []).map(f => `
    <tr>
      <td>${f.name}</td>
      <td class="muted">${f.kind}</td>
      <td class="num">${f.distance_km} km</td>
      <td class="num">${f.eta_minutes} min</td>
      <td>${f.has_antivenom
          ? `<span class="tag ok">${f.antivenom_vials} vials</span>`
          : '<span class="tag no">none</span>'}</td>
      <td>${f.meets_requirements
          ? '<span class="tag ok">sufficient</span>'
          : `<span class="tag warn">missing ${f.missing_capabilities.join(', ')}</span>`}</td>
      <td class="muted">${f.stock_reported_hours_ago}h ago · ${f.stock_confidence}</td>
    </tr>`).join('');
  $('facilities').innerHTML = rows || '<tr><td colspan="7" class="muted">No location selected.</td></tr>';
  $('facNote').textContent =
    'Town names and coordinates are real. Stock levels, capabilities and report times are simulated — ' +
    'a live deployment would read them from the state health inventory.';

  $('explainOut').innerHTML = '';
}

// --- occlusion -------------------------------------------------------------
$('explain').onclick = async () => {
  const btn = $('explain');
  btn.disabled = true;
  $('explainOut').innerHTML = '<span class="spinner"></span> occluding patches…';
  try {
    let blob = lastBlob;
    if (!blob) blob = await (await fetch(`/static/samples/${pending.sample}`)).blob();
    const fd = new FormData();
    fd.append('image', blob, 'image.jpg');
    const d = await (await fetch('/api/explain', { method: 'POST', body: fd })).json();

    const drop = d.baseline_p_venomous - d.p_background_only;
    $('explainOut').innerHTML = `
      <div class="grid-3">
        <figure><img class="preview" src="${d.overlay}"><figcaption>Occlusion heat — bright areas moved the score most</figcaption></figure>
        <figure><img class="preview" src="${d.foreground_only}"><figcaption>Snake only · P = ${d.p_foreground_only.toFixed(3)}</figcaption></figure>
        <figure><img class="preview" src="${d.background_only}"><figcaption>Background only · P = ${d.p_background_only.toFixed(3)}</figcaption></figure>
      </div>
      <div class="notice">
        Full image scored ${d.baseline_p_venomous.toFixed(3)}. With the snake removed it scored
        ${d.p_background_only.toFixed(3)} (${drop >= 0 ? 'a fall of ' : 'a rise of '}${Math.abs(drop).toFixed(3)}).
        A score that survives with the animal masked out means the model is partly reading habitat,
        not the snake. Took ${d.elapsed_s}s.
      </div>`;
  } catch (e) {
    $('explainOut').textContent = 'Error: ' + e.message;
  }
  btn.disabled = false;
};

// --- evidence tab ----------------------------------------------------------
let metricsCache = null;

async function loadEvidence(force) {
  if (metricsCache && !force) return draw(metricsCache);
  const res = await fetch('/api/metrics');
  if (!res.ok) {
    $('evidence').innerHTML =
      '<div class="card">Run <code>python -m nirvish.evaluate</code> to generate metrics.</div>';
    return;
  }
  metricsCache = await res.json();
  draw(metricsCache);
}

const pct = x => (x * 100).toFixed(1) + '%';

function draw(m) {
  const d = m.discrimination, c = m.calibration, s = m.selective;
  const host = $('evidence');

  host.innerHTML = `
    <div class="tiles">
      ${tile('AUROC', d.auroc.point.toFixed(3),
             `95% CI ${d.auroc.lo.toFixed(3)}–${d.auroc.hi.toFixed(3)}`)}
      ${tile('Calibration error', c.calibrated.ece.toFixed(3),
             `was ${c.uncalibrated.ece.toFixed(3)} before calibration`)}
      ${tile('AURC', s.aurc.toFixed(3), 'area under risk–coverage, lower is better')}
      ${tile('Missed envenomings', pct(s.at_operating_point.missed_envenoming_rate),
             `${s.at_operating_point.fn} of ${d.n} test images`)}
      ${tile('Coverage', pct(s.at_operating_point.coverage),
             `abstains on ${pct(s.at_operating_point.abstain_rate)}`)}
    </div>

    <div class="grid-2">
      <div class="card"><h2>Risk vs coverage</h2>
        <p class="sub">Answer only the confident cases and the error rate should fall. A flat curve
           would mean the model's confidence carries no information.</p>
        <div id="rc"></div></div>
      <div class="card"><h2>Reliability</h2>
        <p class="sub">Predicted probability against observed frequency, after calibration.
           Points on the dashed line are honest probabilities.</p>
        <div id="rel"></div></div>
    </div>

    <div class="card" style="margin-top:18px">
      <h2>Does the model beat "refer everyone"?</h2>
      <p class="sub">The policy any triage tool has to beat is sending every bite to hospital.
         Under a ${m._meta.fn_fp_ratio ?? 50}:1 harm ratio that is a strong baseline.</p>
      <table><thead><tr>
        <th class="num">FN:FP</th><th>Thresholds</th><th class="num">Coverage</th>
        <th class="num">Abstains</th><th class="num">Missed</th>
        <th class="num">Cost/case</th><th class="num">Refer-all</th><th>Verdict</th>
      </tr></thead><tbody>
      ${m.cost_sensitivity.map(r => `<tr>
        <td class="num">${r.fn_fp_ratio}:1</td>
        <td class="muted">${r.thresholds.low.toFixed(2)} / ${r.thresholds.high.toFixed(2)}</td>
        <td class="num">${pct(r.coverage)}</td>
        <td class="num">${pct(r.abstain_rate)}</td>
        <td class="num">${r.fn}</td>
        <td class="num">${r.cost_per_case.toFixed(3)}</td>
        <td class="num">${r.refer_everyone_cost.toFixed(3)}</td>
        <td>${r.beats_refer_everyone
              ? '<span class="tag ok">beats it</span>'
              : '<span class="tag no">no better</span>'}</td>
      </tr>`).join('')}
      </tbody></table>
    </div>

    <div class="grid-2" style="margin-top:18px">
      <div class="card"><h2>Duplicate leakage audit</h2>
        <p class="sub">The dataset was scraped from Google, so we checked whether the same photo
           appears on both sides of the split.</p>
        <table><thead><tr><th class="num">Hamming</th><th class="num">Groups</th>
          <th class="num">Duplicate rate</th><th class="num">Largest group</th></tr></thead><tbody>
        ${m.leakage_comparison.audit.sweep.map(r => `<tr>
          <td class="num">${r.threshold}</td><td class="num">${r.n_groups}</td>
          <td class="num">${pct(r.duplicate_rate)}</td><td class="num">${r.largest_group}</td>
        </tr>`).join('')}</tbody></table>
        <div class="notice">Leak-free split AUROC ${m.leakage_comparison.group_split.auroc.toFixed(3)}
          vs naive split ${m.leakage_comparison.naive_split.auroc.toFixed(3)} —
          a difference of ${m.leakage_comparison.auroc_inflation_from_leakage.toFixed(3)}.
          We expected leakage to inflate results here; it does not, and we report that rather than
          dropping the check.</div>
      </div>

      <div class="card"><h2>Unseen species</h2>
        <p class="sub">A victim photographs whatever bit them. We hold out entire species from
           training to see what happens when the model meets something new.</p>
        <table><tbody>
          <tr><td>Held out</td><td>${m.open_set.held_out_species.join(', ')}</td></tr>
          <tr><td>AUROC on unseen species</td><td class="num">${m.open_set.auroc.toFixed(3)}</td></tr>
          <tr><td>Closed-set AUROC</td><td class="num">${d.auroc.point.toFixed(3)}</td></tr>
          <tr><td>Drop</td><td class="num">${m.open_set.auroc_drop_vs_closed_set.toFixed(3)}</td></tr>
        </tbody></table>
        <div class="notice">This is the number that decides whether the system is deployable,
          and it is the one most projects never measure.</div>
      </div>
    </div>

    <div class="card" style="margin-top:18px">
      <h2>Where it fails</h2>
      <p class="sub">Per-species accuracy on the held-out test split.</p>
      <table><thead><tr><th>Species</th><th>Class</th><th class="num">n</th>
        <th class="num">Mean P(venomous)</th><th class="num">Accuracy</th></tr></thead><tbody>
      ${m.per_species.map(r => `<tr>
        <td>${r.species}</td>
        <td>${r.venomous ? '<span class="tag no">venomous</span>' : '<span class="tag ok">harmless</span>'}</td>
        <td class="num">${r.n_test}</td>
        <td class="num">${r['mean_predicted_venomous_prob'].toFixed(2)}</td>
        <td class="num">${pct(r['accuracy_at_0.5'])}</td>
      </tr>`).join('')}
      </tbody></table>
    </div>`;

  Charts.riskCoverage(s.risk_coverage_curve, $('rc'));
  Charts.reliability(c.reliability_curve_calibrated, $('rel'));
}

function tile(label, value, note) {
  return `<div class="tile"><div class="label">${label}</div>
          <div class="value">${value}</div><div class="note">${note}</div></div>`;
}
