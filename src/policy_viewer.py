"""Local interactive viewer for saved single-mirror and randomized-scene policies."""
import argparse
import csv
import html
import json
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
from stable_baselines3 import PPO
from optics_env import ContinuousOpticsEnv
from optics_experiment import load_scene_splits, puzzle_from_data, rollout, rollout_scenes
from optics_render import save_playback

DEFAULT_RUNS = Path('experiments')
EXPERIMENT_ROOTS = {}
EXPERIMENT_SECTIONS = [
    ('01 · Problem 1 — pose diversity', [
        ('runs-single', 'Start-pose diversity'),
        ('runs-single-mirror-baseline', 'Single-mirror baseline'),
        ('runs-two-mirror-baseline', 'Two-mirror baseline'),
    ]),
    ('02 · Problem 1 — endpoint randomization', [
        ('runs-single-source-goal', 'Source/goal randomization'),
        ('runs-single-source-goal-standard-rewards', 'Source/goal · standard rewards'),
    ]),
    ('03 · Problem 1 — reward and movement follow-ups', [
        ('runs-movement-penalties', 'Movement-penalty sweep'),
        ('runs-reflection-bonuses', 'Reflection-bonus sweep'),
        ('runs-controlled-two-mirror-ablations', 'Controlled two-mirror ablations'),
    ]),
    ('04 · Problem 2 — increasing puzzle difficulty', [
        ('runs-progression', 'Randomized-scene progression'),
        ('runs-required-two-mirrors', 'Required-two-mirror transfer'),
        ('runs-barrier-training', 'Barrier training · near-witness vs random'),
        ('runs-generalized-curriculum-v1', 'Generalized curriculum'),
    ]),
    ('05 · Problem 2 — RRT teacher and DAgger', [
        ('runs-route-teacher-v2', 'RRT route teacher · BC + PPO'),
        ('runs-route-teacher-dagger-v1', 'Route-teacher DAgger · initial'),
        ('runs-route-teacher-dagger-v2', 'Route-teacher DAgger · extended'),
    ]),
    ('06 · Problem 2 — symmetry and canonicalization', [
        ('runs-route-teacher-symmetry-v1', 'Symmetry transfer'),
        ('runs-canonical-generalized-dagger-v1', 'Canonicalized generalized DAgger'),
        ('runs-raw-generalized-dagger-v1', 'Raw vs canonicalized coordinates'),
    ]),
    ('07 · Follow-ups — switched mirror identity', [
        ('runs-switched-mirror-policy-v1', 'Flexible-assignment policy'),
        ('runs-switched-mirror-augmentation-v1', 'Mirror-slot permutation augmentation'),
        ('runs-canonical-mirror-augmentation-v1', 'Canonical policy · mirror augmentation'),
    ]),
]
EXPERIMENT_PRESENTATION = {
    folder: {'section': section, 'section_order': section_index,
             'order': item_index, 'label': label}
    for section_index, (section, items) in enumerate(EXPERIMENT_SECTIONS)
    for item_index, (folder, label) in enumerate(items)
}
MERGED_EXPERIMENT_ROOTS = {
    'runs-movement-penalty-very-high': 'runs-movement-penalties',
}
HIDDEN_EXPERIMENT_ROOTS = {
    'runs-one-mirror',
    'runs-two-mirror-double-steps-only',
    'runs-two-mirror-step-cost-01-only',
    'runs-two-mirror-double-steps-cost-01',
}
EXPERIMENT_CONTEXT = {
    'runs-single': (
        'Does a larger and more varied bank of mirror starting poses help PPO solve unseen starts?',
        'This establishes whether exposure to diverse starts is enough to teach reliable control on the simplest puzzle.'),
    'runs-single-mirror-baseline': (
        'How do fixed versus randomized mirror positions and angles affect a one-mirror policy?',
        'It provides the simple-task baseline for interpreting later two-mirror and layout-generalization results.'),
    'runs-two-mirror-baseline': (
        'How well do one- and two-mirror policies transfer across fixed or randomized mirror starts?',
        'It shows how adding a second controllable mirror changes the difficulty and transfer gap.'),
    'runs-two-mirror-double-steps-only': (
        'Does doubling PPO training time improve the two-mirror baseline?',
        'This separates a training-budget effect from changes to rewards or task design.'),
    'runs-two-mirror-step-cost-01-only': (
        'What changes when the per-step penalty is raised while other baseline settings are retained?',
        'It checks whether stronger pressure to finish quickly changes solution rate or policy behavior.'),
    'runs-two-mirror-double-steps-cost-01': (
        'What is the combined effect of longer training and a higher step cost?',
        'It helps distinguish an interaction between training time and reward shaping from either change alone.'),
    'runs-single-source-goal': (
        'Can one-mirror policies generalize when the laser source, target, or both vary?',
        'It tests whether the policy learns reusable geometry or memorizes one source-to-target arrangement.'),
    'runs-single-source-goal-standard-rewards': (
        'Do standard reward costs change the source-and-target randomization results?',
        'This matched follow-up checks whether earlier transfer scores were being limited by reward settings.'),
    'runs-movement-penalties': (
        'How do translation and rotation penalties affect solving and mirror movement?',
        'It measures the tradeoff between efficient motion and reliably reaching a solution.'),
    'runs-reflection-bonuses': (
        'Do bonuses for reflecting from distinct mirrors encourage two-mirror solutions?',
        'It tests whether rewarding the intended behavior improves solving, rather than merely increasing mirror use.'),
    'runs-movement-penalty-very-high': (
        'Does a very high cost for moving mirrors reduce motion without sacrificing too much success?',
        'It extends the movement-cost sweep to test the efficiency-versus-reliability tradeoff.'),
    'runs-controlled-two-mirror-ablations': (
        'How do training duration, start diversity, and action costs affect two-mirror results under controlled comparisons?',
        'Matched banks make it easier to attribute changes to the intervention being varied.'),
    'runs-progression': (
        'How does PPO performance change as scenes add boxes and mirrors?',
        'It maps where the current policy begins to struggle as puzzle complexity increases.'),
    'runs-required-two-mirrors': (
        'Can policies trained on easier scenes transfer to layouts that require two distinct reflections?',
        'A valid two-reflection witness exists in these scenes, so poor results reveal a learning or exploration gap.'),
    'runs-barrier-training': (
        'Does training from starts near a known solution help more than training from random legal starts?',
        'It tests whether the main obstacle is learning mirror control or discovering a useful route from scratch.'),
    'runs-generalized-curriculum-v1': (
        'Do staged task difficulty or witness-based reward shaping help on randomized two-mirror layouts?',
        'It tests whether gradually increasing difficulty can bridge the gap to puzzles proven to require two reflections.'),
    'runs-route-teacher-v2': (
        'Can RRT-generated collision-free routes teach a policy to solve random-start two-mirror puzzles?',
        'The planner supplies action sequences for sparse-reward states, testing whether demonstrations give PPO a useful starting skill.'),
    'runs-route-teacher-dagger-v1': (
        'Does correcting states visited by the learner improve route imitation?',
        'DAgger targets distribution shift by collecting teacher actions on states the policy actually reaches.'),
    'runs-route-teacher-dagger-v2': (
        'Does extended route-teacher DAgger improve over PPO-from-scratch and route-BC baselines on matched and fresh layouts?',
        'The fresh confirmation bank checks whether improvements transfer beyond the historical test scenes.'),
    'runs-route-teacher-symmetry-v1': (
        'Can a policy transfer to rotated and reflected boards by canonicalizing each puzzle before acting?',
        'Square-board symmetries create predictable distribution shifts; canonicalization tests whether aligning coordinates removes them.'),
    'runs-canonical-generalized-dagger-v1': (
        'Does canonicalization plus generalized DAgger transfer to randomized sources, targets, barriers, starts, and board symmetries?',
        'It combines a symmetry-aware representation with learner-state corrections to test broader two-mirror generalization.'),
    'runs-raw-generalized-dagger-v1': (
        'Under matched data and training budgets, does explicit canonicalization outperform learning directly from randomized coordinates?',
        'This ablation isolates whether the coordinate transform itself contributes to broad generalization.'),
    'runs-switched-mirror-policy-v1': (
        'Does training from planner routes that allow either mirror-to-witness assignment make the learned policy more flexible?',
        'It checks whether removing fixed mirror identities in the teacher transfers to the policy.'),
    'runs-switched-mirror-augmentation-v1': (
        'Does swapping mirror observation slots and matching action slots improve the flexible-assignment policy?',
        'It directly tests whether mirror permutation augmentation reduces learned dependence on mirror labels.'),
    'runs-canonical-mirror-augmentation-v1': (
        'Does mirror-slot augmentation further improve a policy that already uses canonicalization?',
        'It tests whether identity invariance adds value after the larger canonicalization gain.'),
}


def experiment_metadata(root_path):
    """Return the report-sequence group and display label for an experiment."""
    path = Path(root_path)
    return EXPERIMENT_PRESENTATION.get(path.name, {
        'section': '08 · Other saved experiments', 'section_order': len(EXPERIMENT_SECTIONS),
        'order': 0, 'label': path.name.replace('-', ' ').replace('_', ' ').title(),
    })


def experiment_sort_key(root_path):
    meta = experiment_metadata(root_path)
    return (meta['section_order'], meta['order'], Path(root_path).name)


PAGE = '''<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Policy viewer</title>
<style>
:root{color-scheme:dark}*{box-sizing:border-box}body{margin:0;background:#080f1d;color:#dae4f3;font:15px/1.45 system-ui,sans-serif;overflow:hidden}
.topbar{height:72px;display:flex;align-items:center;justify-content:space-between;gap:24px;padding:10px 24px;border-bottom:1px solid #233852;background:#0b1423}.topbar h1{margin:0;font-size:1.45rem}.topbar p{margin:0;color:#9db2cd;font-size:.9rem}.brandline{display:flex;align-items:center;gap:12px}.brandmark{display:block;flex:none;width:52px;height:40px;border:1px solid #3c5879;border-radius:9px;background:linear-gradient(145deg,#142b43,#0c1828);overflow:visible}.brandmark .beam-glow{fill:none;stroke:#ffad36;stroke-width:6;stroke-linecap:round;stroke-linejoin:round;opacity:.65;filter:url(#laser-glow)}.brandmark .beam-core{fill:none;stroke:#fff1be;stroke-width:1.7;stroke-linecap:round;stroke-linejoin:round}.brandmark .beam-point{fill:#fff7d8;filter:url(#laser-glow)}
#dashboard{height:calc(100dvh - 72px);max-width:none;padding:14px;display:grid;grid-template-columns:minmax(280px,330px) minmax(0,1fr);gap:14px;margin:0}
.sidebar,.workbench{min-height:0;min-width:0}.sidebar{display:flex;flex-direction:column;gap:12px}.journey,.controls,.results,.playback-panel{background:#101d30;border:1px solid #294361;border-radius:12px}.journey{padding:14px 16px;background:linear-gradient(135deg,#122741,#101d30)}.journey strong{display:block;color:#83d6fc;font-size:.76rem;text-transform:uppercase;letter-spacing:.13em}.journey p{margin:5px 0 0;color:#b5c8df;font-size:.88rem}
.controls{padding:15px}.controls h2,.results h2,.playback-panel h2{font-size:1rem;margin:0 0 12px}.controls form{display:grid;grid-template-columns:1fr 1fr;gap:10px}.controls label{display:grid;gap:4px;min-width:0}.controls label:first-child{grid-column:1/-1}.field-name{display:flex;align-items:center;gap:6px;font-size:.86rem;font-weight:650;color:#d4e1f2}.controls select,.controls input{width:100%;min-width:0}
select,input,button{font:inherit;padding:8px 10px;background:#1a304b;color:white;border:1px solid #3c5879;border-radius:7px;min-height:38px}
select:focus,input:focus,button:focus-visible,.help summary:focus-visible{outline:3px solid #71b7ff;outline-offset:2px}button{grid-column:1/-1;background:#2563a5;border-color:#4b91d4;font-weight:700;cursor:pointer}button:hover{background:#3178bd}
.help{position:relative;display:inline-block}.help summary{list-style:none;display:grid;place-items:center;width:18px;height:18px;border:1px solid #83a7ce;border-radius:50%;font-size:11px;line-height:1;color:#c4dcf5;cursor:pointer}.help summary::-webkit-details-marker{display:none}.help[open] .tip{display:block}.tip{display:none;position:absolute;z-index:5;top:23px;left:0;width:min(290px,80vw);padding:11px 13px;background:#203a58;border:1px solid #6487ad;border-radius:8px;box-shadow:0 8px 24px #0009;color:#edf5ff;font-size:.88rem;font-weight:400}
.steps{color:#91a9c5;font-size:.82rem;margin:10px 0 0}.status{padding:10px 12px;margin:0;background:#0c1727;border:1px solid #233852;border-radius:9px;color:#b7c9df;font-size:.86rem;min-height:42px}
.workbench{display:grid;grid-template-rows:minmax(145px,.3fr) minmax(0,1fr);gap:12px}.results{min-height:0;overflow:auto;padding:12px 16px}.results p{color:#b7c9df;margin:5px 0;font-size:.84rem}.results h2{margin:0;color:#83d6fc;font-size:.84rem;text-transform:uppercase;letter-spacing:.1em}.results h3{font-size:1rem;margin:2px 0 5px}.summary-heading{display:flex;align-items:center;justify-content:space-between;gap:12px}.summary-tag{color:#91a9c5;font-size:.76rem;white-space:nowrap}.summary-points{display:grid;grid-template-columns:1fr 1fr;gap:4px 18px;margin-top:5px}.summary-points p{margin:0}.summary-points b,.result-blurb b{color:#dae4f3}.result-blurb{padding-top:5px;border-top:1px solid #294361}.results table{width:100%;border-collapse:collapse;margin:8px 0 12px;display:block;max-height:32dvh;overflow:auto}.results th,.results td{text-align:left;padding:6px 8px;border-bottom:1px solid #294361;white-space:nowrap;font-size:.82rem}.results th{position:sticky;top:0;background:#101d30;color:#9db2cd}.result-metrics{display:flex;gap:8px;flex-wrap:wrap}.metric{padding:8px 11px;background:#1a304b;border-radius:8px;font-size:.8rem}.metric b{display:block;font-size:1.1rem}.note{font-size:.84rem}.report,.more-results{margin:6px 0;padding:7px 10px;background:#0c1727;border-radius:8px}.report summary,.more-results summary{cursor:pointer;color:#b7d9ff;font-weight:650;font-size:.82rem}.report pre{white-space:pre-wrap;overflow-wrap:anywhere;max-height:45dvh;overflow:auto;color:#c4d2e4;font:12px/1.45 ui-monospace,monospace}
.playback-panel{display:flex;flex-direction:column;min-height:0;overflow:hidden;background:#050a12;border:1px solid #294361;border-radius:12px}.playback-title{display:flex;align-items:center;justify-content:space-between;gap:10px;padding:8px 12px;border-bottom:1px solid #294361;background:#101d30}.playback-title h2{margin:0;font-size:.9rem}.playback-title span{font-size:.8rem;color:#91a9c5}.fullscreen-button{width:auto!important;min-height:30px!important;padding:4px 10px!important;font-size:.78rem!important}#playback{display:block;flex:1;width:100%;min-height:0;border:0;background:#101d30}
@media(max-width:820px){body{overflow:auto}.topbar{height:auto;min-height:66px;align-items:flex-start;flex-direction:column;gap:2px;padding:10px 14px}#dashboard{height:auto;min-height:calc(100dvh - 66px);grid-template-columns:1fr;padding:10px}.workbench{grid-template-rows:minmax(210px,auto) minmax(65vh,1fr)}.results table{max-height:38vh}.summary-points{grid-template-columns:1fr}}
@media(max-width:450px){.controls form{grid-template-columns:1fr}.controls label:first-child,.controls button{grid-column:auto}.topbar p{font-size:.82rem}.tip{left:auto;right:0}}
</style>
<header class="topbar"><div class="brandline"><svg class="brandmark" viewBox="0 0 64 48" role="img" aria-label="Laser beams forming the letters LRL"><defs><filter id="laser-glow" x="-60%" y="-60%" width="220%" height="220%"><feGaussianBlur stdDeviation="2.2" result="blur"/><feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge></filter></defs><path class="beam-glow" d="M7 8V39H17M23 39V8H31C41 8 41 22 31 22H23M32 22L41 39M48 8V39H58"/><path class="beam-core" d="M7 8V39H17M23 39V8H31C41 8 41 22 31 22H23M32 22L41 39M48 8V39H58"/><circle class="beam-point" cx="7" cy="8" r="1.5"/><circle class="beam-point" cx="23" cy="39" r="1.5"/><circle class="beam-point" cx="48" cy="8" r="1.5"/></svg><div><h1>Policy viewer</h1><p>LaserRL · explore the experiments and replay a policy</p></div></div><p>Experiments are grouped in the order of the project story and follow-up studies.</p></header>
<main id="dashboard"><aside class="sidebar"><section class="journey"><strong>About the policy viewer</strong><p>Explore experiment results, compare trained policies, and replay their actions on saved puzzle starts.</p></section>
<section class="controls"><h2>Choose a policy and test start</h2><form id="form">
<label><span class="field-name">Experiment root <details class="help"><summary aria-label="What is an experiment root?">i</summary><span class="tip">A saved experiment folder. It contains the policies, evaluation starts and results for one experiment. The summary panel describes what that experiment changed.</span></details></span><select id="root"></select></label>
<label><span class="field-name">Condition <details class="help"><summary aria-label="What is a condition?">i</summary><span class="tip">A method or setup being compared within this experiment—for example, a baseline versus a canonicalized policy. Comparing conditions within the same experiment keeps its other settings aligned.</span></details></span><select id="condition"></select></label>
<label><span class="field-name">Training seed <details class="help"><summary aria-label="What is a training seed?">i</summary><span class="tip">The random seed used to train this policy. Different seeds produce independently trained policies. Looking across seeds shows whether a result is consistent.</span></details></span><select id="seed"></select></label>
<label><span class="field-name">Checkpoint <details class="help"><summary aria-label="What is a checkpoint?">i</summary><span class="tip"><b>Best validation</b> is the saved policy selected during training using validation performance. <b>Final</b> is the policy at the end of training. Test starts should be treated as evaluation, not used to choose a checkpoint.</span></details></span><select id="checkpoint"><option value="best">Best validation</option><option value="final">Final</option></select></label>
<label><span class="field-name">Start bank <details class="help"><summary aria-label="What is a start bank?">i</summary><span class="tip">A named collection of puzzle starts. Validation starts help select a checkpoint; test or confirmation starts measure performance on held-out layouts. Some experiments use banks with different layouts or mirror poses.</span></details></span><select id="split"></select></label>
<label><span class="field-name">Start index <details class="help"><summary aria-label="What is a start index?">i</summary><span class="tip">The numbered puzzle within the selected bank. Indices start at 0. Change this to inspect another start from the same bank.</span></details></span><input id="index" type="number" min="0" value="0" required></label>
<button>Run policy</button></form><p class="steps">Choose an experiment, policy condition, training seed and checkpoint. Then select a held-out test bank and start index to replay one puzzle.</p></section>
<p id="status" class="status" role="status" aria-live="polite">Loading saved experiments…</p></aside>
<section class="workbench"><section id="results" class="results"><div><h2>Experiment summary</h2><p>Choose an experiment to see what it tests, why it matters, and its main result.</p></div></section><section class="playback-panel"><div class="playback-title"><h2>Policy rollout</h2><span>Step through the selected puzzle</span><button id="fullscreen" class="fullscreen-button" type="button">Full screen</button></div><iframe id="playback" title="Policy playback" allowfullscreen></iframe></section></section></main><script>
let roots=[];let runs=[];const root=document.querySelector('#root'),condition=document.querySelector('#condition'),seed=document.querySelector('#seed'),split=document.querySelector('#split'),index=document.querySelector('#index'),status=document.querySelector('#status'),checkpointLabel=document.querySelector('#checkpoint').parentElement;
fetch('/roots').then(r=>{if(!r.ok)throw Error('Could not load experiment roots');return r.json()}).then(data=>{roots=data;let groups=new Map();roots.forEach(x=>{if(!groups.has(x.group))groups.set(x.group,[]);groups.get(x.group).push(x)});groups.forEach((items,label)=>{const optgroup=document.createElement('optgroup');optgroup.label=label;items.forEach(x=>optgroup.append(new Option(x.name,x.id)));root.append(optgroup)});if(!roots.length){status.textContent='No saved policy runs were found.';return}loadRuns()}).catch(err=>status.textContent=err.message);
root.onchange=loadRuns;
async function loadRuns(){condition.replaceChildren();seed.replaceChildren();split.replaceChildren();runs=[];const panel=document.querySelector('#results');panel.hidden=false;panel.innerHTML='<h2>Experiment summary</h2><p>Loading experiment findings…</p>';if(!root.value)return;status.textContent='Loading policies…';try{const [runResponse,summaryResponse]=await Promise.all([fetch('/runs?root='+encodeURIComponent(root.value)),fetch('/experiment-summary?root='+encodeURIComponent(root.value))]);if(!runResponse.ok)throw Error('Could not load policies');runs=await runResponse.json();if(summaryResponse.ok)renderSummary(await summaryResponse.json());[...new Set(runs.map(x=>x.condition))].forEach(x=>condition.add(new Option(x,x)));if(!runs.length){status.textContent='No saved policies found in this experiment root.';return}updateSeeds()}catch(err){status.textContent=err.message}}
function resultTable(title,conditions){if(!conditions||!conditions.length)return '';const rows=conditions.map(x=>'<tr><td>'+x.condition+'</td><td>'+x.seed_rates.map(v=>v.toFixed(1)+'%').join(' / ')+'</td><td>'+x.mean_rate.toFixed(1)+'% ± '+x.sd_rate.toFixed(1)+' pp</td><td>'+x.solved+'/'+x.episodes+'</td><td>'+x.mean_invalid_actions.toFixed(1)+'</td></tr>').join('');return '<h3>'+title+'</h3><table><thead><tr><th>Condition</th><th>Per-seed solve rate</th><th>Mean ± SD</th><th>Scenes solved</th><th>Mean invalid actions</th></tr></thead><tbody>'+rows+'</tbody></table>'}
function renderSummary(data){const panel=document.querySelector('#results');if(!data){data={title:'Experiment summary',description:'A saved results summary is not available for this experiment.'}}let details='';const tables=resultTable(data.main_title||'Held-out results',data.conditions||[])+(data.confirmation?resultTable(data.confirmation_title||'Fresh confirmation bank',data.confirmation):'');let planner='';if(data.planner){planner='<div class="result-metrics"><div class="metric"><b>'+data.planner.replayed_solves+'/'+data.planner.test_scenes+'</b>held-out routes replayed</div><div class="metric"><b>'+data.planner.invalid_actions+'</b>rejected actions</div><div class="metric"><b>'+data.planner.mean_steps.toFixed(1)+' steps</b>mean route length</div><div class="metric"><b>'+data.demonstrations+'</b>BC demonstrations</div></div>'}if(data.corrections){planner+='<div class="result-metrics"><div class="metric"><b>'+data.corrections.labels+'</b>DAgger labels</div><div class="metric"><b>'+data.corrections.failures+'</b>planner failures</div></div>'}if(tables||planner){details='<details class="more-results"><summary>Show seed-level results and additional metrics</summary>'+tables+planner+(data.total_steps?'<p class="note">PPO training budget: '+Number(data.total_steps).toLocaleString()+' steps per seed.</p>':'')+'</details>'}if(data.report){details+='<details class="report"><summary>Read the detailed experiment report</summary><pre>'+data.report+'</pre></details>'}panel.innerHTML='<div class="summary-heading"><div><h2>Experiment summary</h2><h3>'+data.title+'</h3></div><span class="summary-tag">Test question &amp; takeaway</span></div><div class="summary-points"><p><b>What it tests:</b> '+(data.question||'How the policy performs in this experiment.')+'</p><p><b>Why it matters:</b> '+(data.importance||'It helps explain which changes support reliable generalization.')+'</p></div><p class="result-blurb"><b>Result:</b> '+(data.description||'Open the details for saved results.')+'</p>'+details;panel.hidden=false}
function updateSeeds(){seed.replaceChildren();runs.filter(x=>x.condition===condition.value).forEach(x=>seed.add(new Option(x.seed,x.seed)));updateSplits()}
function updateSplits(){const run=runs.find(x=>x.condition===condition.value&&x.seed===seed.value);split.replaceChildren();checkpointLabel.style.display=condition.value==='route_teacher_demo'?'none':'grid';if(!run)return;Object.entries(run.splits).forEach(([name,count])=>split.add(new Option(name.replaceAll('_',' ')+' ('+count+')',name)));updateIndex()}
function updateIndex(){const run=runs.find(x=>x.condition===condition.value&&x.seed===seed.value);if(!run)return;index.max=run.splits[split.value]-1;index.value=Math.min(+index.value,+index.max)}
condition.onchange=updateSeeds;seed.onchange=updateSplits;split.onchange=updateIndex;
document.querySelector('#form').onsubmit=async e=>{e.preventDefault();status.textContent='Running policy…';try{const q=new URLSearchParams({root:root.value,condition:condition.value,seed:seed.value,checkpoint:document.querySelector('#checkpoint').value,split:split.value,index:index.value});const r=await fetch('/rollout?'+q);if(!r.ok)throw Error(await r.text());document.querySelector('#playback').srcdoc=await r.text();status.textContent='Playback ready.'}catch(err){status.textContent=err.message}};
document.querySelector('#fullscreen').onclick=async()=>{const frame=document.querySelector('#playback');try{if(document.fullscreenElement)await document.exitFullscreen();else await frame.requestFullscreen()}catch(err){status.textContent='Full screen is unavailable in this browser.'}};
</script></html>'''


def list_runs(root):
    """Discover supported runs, including bank sizes for the UI."""
    manifest_path, bank_path = root / 'manifest.json', root / 'banks.json'
    if manifest_path.is_file() and bank_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        banks = json.loads(bank_path.read_text())
        if manifest.get('format') == 'route-teacher-dagger-v1':
            runs = []
            splits = {name: len(banks[name]) for name in
                      ('matched_validation', 'matched_test', 'fresh_confirmation')}
            for condition in manifest['conditions']:
                for run in sorted((root / condition).glob('seed-*')):
                    if (run / 'best.zip').is_file():
                        runs.append({'condition': condition,
                                     'seed': run.name.removeprefix('seed-'),
                                     'splits': splits})
            demonstrations = root / 'route-demonstrations.json'
            if demonstrations.is_file():
                runs.append({'condition': 'route_teacher_demo', 'seed': 'planner',
                             'splits': {'demonstration': len(json.loads(demonstrations.read_text()))}})
            return runs
        if manifest.get('format') == 'route-teacher-symmetry-v1':
            runs = []
            splits = {'validation': len(banks['validation']), 'test': len(banks['test'])}
            if 'canonicalized_test' in banks:
                splits['canonicalized_test'] = len(banks['canonicalized_test'])
            for condition in manifest['conditions']:
                for run in sorted((root / condition).glob('seed-*')):
                    if (run / 'best.zip').is_file():
                        runs.append({'condition': condition,
                                     'seed': run.name.removeprefix('seed-'),
                                     'splits': splits})
            demonstrations = root / 'route-demonstrations.json'
            if demonstrations.is_file():
                runs.append({'condition': 'route_teacher_demo', 'seed': 'planner',
                             'splits': {'demonstration': len(json.loads(demonstrations.read_text()))}})
            return runs
        if manifest.get('format') == 'canonical-generalized-dagger-v1':
            splits = {'validation': len(banks['validation']), 'test': len(banks['test'])}
            runs = []
            for condition, directory in (('initial_dagger', 'initial_dagger'),
                                         ('canonical_generalized_dagger', 'canonical_dagger_ppo')):
                for run in sorted((root / directory).glob('seed-*')):
                    if (run / 'best.zip').is_file():
                        runs.append({'condition': condition,
                                     'seed': run.name.removeprefix('seed-'),
                                     'splits': splits})
            return runs
        if manifest.get('format') == 'raw-generalized-ablation-v1':
            splits = {'validation': len(banks['validation']), 'test': len(banks['test'])}
            runs = [{'condition': 'raw_coordinates',
                     'seed': run.name.removeprefix('seed-'), 'splits': splits}
                    for run in sorted((root / 'raw_generalized_dagger').glob('seed-*'))
                    if (run / 'best.zip').is_file()]
            canonical_root = Path(manifest['paired_canonical_run'])
            if not canonical_root.is_absolute():
                canonical_root = Path.cwd() / canonical_root
            runs.extend({'condition': 'canonicalized',
                         'seed': run.name.removeprefix('seed-'), 'splits': splits}
                        for run in sorted((canonical_root / 'canonical_dagger_ppo').glob('seed-*'))
                        if (run / 'best.zip').is_file())
            return runs
        if manifest.get('format') == 'generalized-two-mirror-curriculum-v1':
            runs = []
            splits = {
                'fixed_near': len(banks['validation_fixed']),
                'randomized_near': len(banks['validation_randomized']),
                'randomized_random': len(banks['test_randomized']),
            }
            if 'validation_randomized_random' in banks:
                splits['randomized_random_validation'] = len(banks['validation_randomized_random'])
            for condition in manifest['conditions']:
                for run in sorted((root / condition).glob('seed-*')):
                    if (run / 'best.zip').is_file():
                        runs.append({'condition': condition, 'seed': run.name.removeprefix('seed-'),
                                     'splits': splits})
            demonstrations = root / 'route-demonstrations.json'
            if demonstrations.is_file():
                runs.append({'condition': 'route_teacher_demo', 'seed': 'planner',
                             'splits': {'demonstration': len(json.loads(demonstrations.read_text()))}})
            return runs
        if manifest.get('format') == 'route-teacher-bc-ppo-v1':
            runs = []
            splits = {
                'validation_random_start': len(banks['validation']['random_start']),
                'test_random_start': len(banks['test']['random_start']),
            }
            for condition in manifest['conditions']:
                for run in sorted((root / condition).glob('seed-*')):
                    if (run / 'best.zip').is_file():
                        runs.append({'condition': condition, 'seed': run.name.removeprefix('seed-'),
                                     'splits': splits})
            demonstrations = root / 'route-demonstrations.json'
            if demonstrations.is_file():
                runs.append({'condition': 'route_teacher_demo', 'seed': 'planner',
                             'splits': {'demonstration': len(json.loads(demonstrations.read_text()))}})
            return runs
        if 'conditions' in manifest and 'common_random' in banks:
            runs = []
            for condition in manifest['conditions']:
                for run in sorted((root / condition).glob('seed-*')):
                    if (run / 'best.zip').is_file():
                        runs.append({'condition': condition, 'seed': run.name.removeprefix('seed-'),
                                     'splits': {'validation': len(banks[condition]['validation']),
                                                'test': len(banks[condition]['test']),
                                                'common_random_test': len(banks['common_random'])}})
            if root.name == 'runs-movement-penalties':
                extension = root.parent / 'runs-movement-penalty-very-high'
                if (extension / 'manifest.json').is_file() and (extension / 'banks.json').is_file():
                    extension_banks = json.loads((extension / 'banks.json').read_text())
                    for run in sorted((extension / '5_very_high').glob('seed-*')):
                        if (run / 'best.zip').is_file():
                            runs.append({
                                'condition': '5_very_high',
                                'seed': run.name.removeprefix('seed-'),
                                'splits': {
                                    'validation': len(extension_banks['5_very_high']['validation']),
                                    'test': len(extension_banks['5_very_high']['test']),
                                    'common_random_test': len(extension_banks['common_random']),
                                },
                            })
            return runs
    runs = []
    for run in sorted(root.glob('boxes-*-mirrors-*/seed-*')):
        if (run / 'best.zip').is_file() and (run / 'splits.json').is_file():
            data = json.loads((run / 'splits.json').read_text())
            runs.append({'condition': run.parent.name, 'seed': run.name.removeprefix('seed-'),
                         'splits': {name: len(data[name]) for name in ('validation', 'test')}})
    return runs


def make_playback(root, condition, seed, split, index, checkpoint='best'):
    manifest_path = root / 'manifest.json'
    if condition == 'route_teacher_demo':
        if seed != 'planner' or split != 'demonstration':
            raise ValueError('Invalid route-teacher demonstration selection')
        demonstrations = json.loads((root / 'route-demonstrations.json').read_text())
        if index < 0 or index >= len(demonstrations):
            raise ValueError('Demonstration index is out of range')
        manifest = json.loads(manifest_path.read_text())
        if manifest.get('format') not in ('route-teacher-bc-ppo-v1',
                                          'route-teacher-dagger-v1',
                                          'route-teacher-symmetry-v1',
                                          'generalized-two-mirror-curriculum-v1'):
            raise ValueError('This experiment does not include route demonstrations')
        item = demonstrations[index]
        puzzle = puzzle_from_data(item['puzzle'])
        env = ContinuousOpticsEnv(puzzle, **manifest['environment'])
        try:
            obs, _ = env.reset(seed=10000 + index,
                               options={'mirror_poses': item['start']})
            frames = [env.frame()]
            scales = np.array([env.max_move, env.max_move, env.max_rotation], dtype=float)
            for target in item['route']:
                difference = np.asarray(target, dtype=float) - env.mirror_poses
                difference[:, 2] = (difference[:, 2] + np.pi / 2) % np.pi - np.pi / 2
                action = np.clip((difference / scales).reshape(-1), -1, 1)
                obs, _, terminated, truncated, info = env.step(action)
                if not info['action_valid']:
                    raise RuntimeError('Saved route teacher action was rejected')
                frames.append(env.frame())
                if terminated or truncated:
                    break
            if not info['solved']:
                raise RuntimeError('Saved route teacher demonstration did not solve the scene')
        finally:
            env.close()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'playback.html'
            save_playback(path, puzzle, frames,
                          title=f'Route teacher / random start / demonstration {index}')
            return path.read_text()

    matches = [r for r in list_runs(root) if r['condition'] == condition and r['seed'] == seed]
    if not matches or split not in matches[0]['splits'] or checkpoint not in ('best', 'final'):
        raise ValueError('Invalid policy, checkpoint, or start bank')
    if index < 0 or index >= matches[0]['splits'][split]:
        raise ValueError('Start index is out of range')
    if root.name == 'runs-movement-penalties' and condition == '5_very_high':
        root = root.parent / 'runs-movement-penalty-very-high'
        manifest_path = root / 'manifest.json'
    if manifest_path.is_file() and json.loads(manifest_path.read_text()).get('format') == 'canonical-generalized-dagger-v1':
        directory = 'initial_dagger' if condition == 'initial_dagger' else 'canonical_dagger_ppo'
        run = root / directory / ('seed-' + seed)
    elif manifest_path.is_file() and json.loads(manifest_path.read_text()).get('format') == 'raw-generalized-ablation-v1':
        manifest = json.loads(manifest_path.read_text())
        if condition == 'canonicalized':
            canonical_root = Path(manifest['paired_canonical_run'])
            if not canonical_root.is_absolute():
                canonical_root = Path.cwd() / canonical_root
            run = canonical_root / 'canonical_dagger_ppo' / ('seed-' + seed)
        else:
            run = root / 'raw_generalized_dagger' / ('seed-' + seed)
    else:
        run = root / condition / ('seed-' + seed)
    checkpoint_path = run / f'{checkpoint}.zip'
    if not checkpoint_path.is_file():
        raise ValueError('Selected checkpoint is unavailable')
    model = PPO.load(checkpoint_path, device='cpu')
    if (root / 'banks.json').is_file() and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        banks = json.loads((root / 'banks.json').read_text())
        if manifest.get('format') == 'canonical-generalized-dagger-v1':
            item = banks[split][index]
            puzzle = puzzle_from_data(item['puzzle'])
            from symmetry import CanonicalizedEnv
            env = CanonicalizedEnv(ContinuousOpticsEnv(puzzle, **manifest['environment']))
            try:
                _, frames = rollout_scenes(env, [item], model, record=True)
            finally:
                env.close()
        elif manifest.get('format') == 'raw-generalized-ablation-v1':
            item = banks[split][index]
            puzzle = puzzle_from_data(item['puzzle'])
            env = ContinuousOpticsEnv(puzzle, **manifest['environment'])
            if condition == 'canonicalized':
                from symmetry import CanonicalizedEnv
                env = CanonicalizedEnv(env)
            try:
                _, frames = rollout_scenes(env, [item], model, record=True)
            finally:
                env.close()
        elif manifest.get('format') == 'generalized-two-mirror-curriculum-v1':
            bank_name = {'fixed_near': 'validation_fixed',
                         'randomized_near': 'validation_randomized',
                         'randomized_random_validation': 'validation_randomized_random',
                         'randomized_random': 'test_randomized'}[split]
            saved = banks[bank_name][index]
            pose_kind = 'random' if split in ('randomized_random_validation', 'randomized_random') else 'near'
            item = {'puzzle': saved['puzzle'], 'mirror_poses': saved['starts'][pose_kind]}
            puzzle = puzzle_from_data(item['puzzle'])
            env = ContinuousOpticsEnv(puzzle, **manifest['environment'])
            try:
                _, frames = rollout_scenes(env, [item], model, record=True)
            finally:
                env.close()
        elif manifest.get('format') in ('route-teacher-dagger-v1',
                                        'route-teacher-symmetry-v1'):
            item = banks[split][index]
            puzzle = puzzle_from_data(item['puzzle'])
            env = ContinuousOpticsEnv(puzzle, **manifest['environment'])
            try:
                _, frames = rollout_scenes(env, [item], model, record=True)
            finally:
                env.close()
        else:
            if manifest.get('format') == 'route-teacher-bc-ppo-v1':
                bank_name = 'validation' if split == 'validation_random_start' else 'test'
                item = banks[bank_name]['random_start'][index]
            else:
                item = banks['common_random'][index] if split == 'common_random_test' else banks[condition][split][index]
            config = manifest.get('condition_environments', {}).get(condition, manifest['environment'])
            if manifest.get('format') in ('source-goal-scenes-v1', 'route-teacher-bc-ppo-v1'):
                puzzle = puzzle_from_data(item['puzzle'])
                env = ContinuousOpticsEnv(puzzle, **config)
                try:
                    _, frames = rollout_scenes(env, [item], model, record=True)
                finally:
                    env.close()
            else:
                puzzle = puzzle_from_data(manifest['puzzle'])
                env = ContinuousOpticsEnv(puzzle, **config)
                try:
                    _, frames = rollout(env, [item], model, record=True)
                finally:
                    env.close()
    else:
        config = json.loads((run / 'config.json').read_text())
        _, data = load_scene_splits(run / 'splits.json')
        episode = data[split][index]
        puzzle = puzzle_from_data(episode['puzzle'])
        env = ContinuousOpticsEnv(puzzle, **config['env'])
        try:
            _, frames = rollout_scenes(env, [episode], model, record=True)
        finally:
            env.close()
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / 'playback.html'
        save_playback(path, puzzle, frames[0], title=f'{condition} / seed {seed} / {checkpoint} / {split} {index}')
        return path.read_text()


def summarize_saved_metrics(root):
    """Build a compact held-out results table from older summary artifacts."""
    rows = []
    summary_path = root / 'summary.json'
    if summary_path.is_file():
        try:
            data = json.loads(summary_path.read_text())
            if isinstance(data, list):
                rows = data
        except (OSError, json.JSONDecodeError):
            pass
    if not rows:
        for path in (root / 'summary.csv', root / 'test-summary.csv'):
            if path.is_file():
                try:
                    with path.open(newline='') as stream:
                        rows = list(csv.DictReader(stream))
                    if rows:
                        break
                except OSError:
                    pass
    if not rows:
        return None
    if root.name == 'runs-movement-penalties':
        extension_summary = root.parent / 'runs-movement-penalty-very-high' / 'summary.json'
        if extension_summary.is_file():
            try:
                extension_rows = json.loads(extension_summary.read_text())
                if isinstance(extension_rows, list):
                    rows.extend(extension_rows)
            except (OSError, json.JSONDecodeError):
                pass

    groups = {}
    for row in rows:
        if not isinstance(row, dict) or 'solve_rate' not in row:
            continue
        split = str(row.get('split', '')).strip()
        if split.lower() in ('train', 'validation', 'val'):
            continue
        if split and not any(word in split.lower() for word in
                             ('test', 'confirm', 'heldout', 'held_out', 'own')):
            continue
        study = str(row.get('study', '')).strip()
        condition = str(row.get('condition', row.get('method', 'Policy')))
        if study and study not in condition:
            condition = study.replace('_', ' ') + ' · ' + condition
        policy = str(row.get('policy', '')).strip()
        label = condition + (f' · {policy}' if policy and policy != 'ppo' else '')
        if split:
            label += f' — {split.replace("_", " ")}'
        groups.setdefault(label, []).append(row)

    conditions = []
    for label, entries in groups.items():
        rates = [100 * float(item['solve_rate']) for item in entries]
        solved = sum(round(float(item['solve_rate']) * int(float(item.get('episodes', 0) or 0)))
                     for item in entries)
        episodes = sum(int(float(item.get('episodes', 0) or 0)) for item in entries)
        invalid = [float(item.get('mean_invalid_actions', item.get('invalid_actions', 0)) or 0)
                   for item in entries]
        conditions.append({
            'condition': label,
            'seed_rates': rates,
            'mean_rate': float(np.mean(rates)),
            'sd_rate': float(np.std(rates)),
            'solved': solved,
            'episodes': episodes,
            'mean_invalid_actions': float(np.mean(invalid)),
        })
    if not conditions:
        return None

    report_title = ('Movement-penalty sweep + very-high extension'
                    if root.name == 'runs-movement-penalties'
                    else root.name.replace('-', ' ').replace('_', ' ').title())
    test_rows = [item for item in conditions if 'validation' not in item['condition'].lower()]
    if test_rows:
        shared_rows = [item for item in test_rows
                       if 'common random' in item['condition'].lower()]
        headline_rows = shared_rows or test_rows
        best = max(headline_rows, key=lambda item: item['mean_rate'])
        bank_label = 'shared random-start bank' if shared_rows else 'held-out test results'
        description = (f"On the {bank_label}, the highest listed solve rate is "
                       f"{best['mean_rate']:.1f}% ± {best['sd_rate']:.1f} percentage points "
                       f"for {best['condition']}. Expand the results for the other reported banks.")
    else:
        description = 'Saved evaluation metrics are aggregated by condition and seed.'
    if root.name == 'runs-movement-penalties':
        shared_rows = [item for item in conditions
                       if 'common random' in item['condition'].lower()]
        combined_best = max(shared_rows or conditions, key=lambda item: item['mean_rate'])
        description = ("Combined movement-penalty sweep: settings from 0.0/0.0 through 2.0/0.4, "
                       "plus the very-high 5.0/1.0 follow-up. On the shared random-start bank, "
                       f"the highest listed rate is {combined_best['mean_rate']:.1f}% ± "
                       f"{combined_best['sd_rate']:.1f} pp for {combined_best['condition']}. "
                       "Expand the results for every setting and test bank.")
    return {'title': report_title, 'description': description,
            'main_title': 'Saved held-out evaluation results',
            'conditions': conditions}


def experiment_summary(root):
    """Return the route-teacher test and planner metrics for the viewer panel."""
    manifest_path = root / 'manifest.json'
    if not manifest_path.is_file():
        return summarize_saved_metrics(root)
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('format') == 'canonical-generalized-dagger-v1':
        def summary_from_file(path, method):
            with (root / path).open(newline='') as stream:
                entries = [row for row in csv.DictReader(stream) if row.get('method') == method]
            if not entries:
                return []
            rates = [100 * float(row['solve_rate']) for row in entries]
            solved = sum(round(float(row['solve_rate']) * int(row['episodes'])) for row in entries)
            episodes = sum(int(row['episodes']) for row in entries)
            return [{'condition': method, 'seed_rates': rates,
                     'mean_rate': float(np.mean(rates)), 'sd_rate': float(np.std(rates)),
                     'solved': solved, 'episodes': episodes,
                     'mean_invalid_actions': float(np.mean(
                         [float(row['mean_invalid_actions']) for row in entries]))}]

        return {
            'title': 'Canonicalized generalized DAgger results',
            'description': '64 independently sampled held-out layouts, each evaluated across all eight board symmetries (512 episodes per seed). Checkpoints were selected using a separate 24-layout validation bank. The initial DAgger baseline uses the same test scenes.',
            'main_title': 'Held-out test bank',
            'conditions': summary_from_file('initial-dagger-test-summary.csv', 'initial_dagger')
                          + summary_from_file('extended-test-summary.csv',
                                              'canonical_generalized_dagger_extended'),
            'total_steps': manifest.get('additional_steps_per_seed', 0)
                           + manifest.get('extension_steps_per_seed', 0),
        }
    if manifest.get('format') == 'raw-generalized-ablation-v1':
        with (root / 'paired-test-summary.csv').open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        conditions = []
        for condition, rate_key, invalid_key, solved_key in (
                ('raw_coordinates', 'raw_solve_rate', 'raw_invalid_actions', 'raw_solved'),
                ('canonicalized', 'canonical_solve_rate', 'canonical_invalid_actions', 'canonical_solved')):
            rates = [float(row[rate_key]) for row in rows]
            invalids = [float(row[invalid_key]) for row in rows]
            solved = sum(int(row[solved_key]) for row in rows)
            episodes = sum(int(row['episodes']) for row in rows)
            conditions.append({'condition': condition, 'seed_rates': rates,
                               'mean_rate': float(np.mean(rates)),
                               'sd_rate': float(np.std(rates)), 'solved': solved,
                               'episodes': episodes,
                               'mean_invalid_actions': float(np.mean(invalids))})
        return {
            'title': 'Raw coordinates versus canonicalization',
            'description': 'Matched generalized correction states, PPO budgets, and held-out scenes across three seeds. Raw policies act directly in world coordinates; canonicalized policies transform observations and actions through the canonical frame.',
            'main_title': 'Paired held-out test bank',
            'conditions': conditions,
        }
    if manifest.get('format') == 'route-teacher-dagger-v1':
        def summarize_csv(path, split):
            grouped = {}
            with (root / path).open(newline='') as stream:
                for row in csv.DictReader(stream):
                    if row['split'] != split:
                        continue
                    key = (row['condition'], int(row['seed']))
                    grouped.setdefault(key, []).append(row)
            conditions = []
            for condition in sorted({key[0] for key in grouped}):
                seeds = sorted(seed for name, seed in grouped if name == condition)
                rates, invalids, solved, episodes = [], [], 0, 0
                for seed in seeds:
                    rows = grouped[(condition, seed)]
                    count = len(rows)
                    rate = 100 * sum(int(row['solved']) for row in rows) / count
                    rates.append(rate)
                    invalids.append(float(np.mean([float(row['invalid_actions']) for row in rows])))
                    solved += sum(int(row['solved']) for row in rows)
                    episodes += count
                conditions.append({
                    'condition': condition, 'seed_rates': rates,
                    'mean_rate': float(np.mean(rates)), 'sd_rate': float(np.std(rates)),
                    'solved': solved, 'episodes': episodes,
                    'mean_invalid_actions': float(np.mean(invalids)),
                })
            return conditions

        correction_path = root / 'dagger-corrections.csv'
        corrections = {'labels': 0, 'failures': 0}
        if correction_path.is_file():
            with correction_path.open(newline='') as stream:
                for row in csv.DictReader(stream):
                    corrections['labels'] += int(row['new_labels'])
                    corrections['failures'] += int(row['planner_failures'])
        return {
            'title': 'Route-teacher DAgger results',
            'description': 'Mean ± standard deviation across three seeds. The matched table uses the historical 64-scene test bank; the confirmation table uses 64 new layouts from the same certified puzzle family. Neither test bank selected checkpoints.',
            'main_title': 'Matched held-out test bank',
            'conditions': summarize_csv('test-episodes.csv', 'matched_test'),
            'confirmation': summarize_csv('confirmation-episodes.csv', 'fresh_confirmation'),
            'corrections': corrections,
            'total_steps': manifest.get('training_budget_per_seed', 0),
        }
    if manifest.get('format') == 'route-teacher-symmetry-v1':
        def summarize_methods(path):
            grouped = {}
            with (root / path).open(newline='') as stream:
                for row in csv.DictReader(stream):
                    method = row.get('method', row.get('condition'))
                    if method == 'canonicalized_by_symmetry':
                        continue
                    key = (method, int(row['seed']))
                    grouped.setdefault(key, []).append(row)
            result = []
            for method in sorted({key[0] for key in grouped}):
                seeds = sorted(seed for name, seed in grouped if name == method)
                rates, invalids, solved, episodes = [], [], 0, 0
                for seed in seeds:
                    entries = grouped[(method, seed)]
                    count = len(entries)
                    rate = 100 * sum(int(row['solved']) for row in entries) / count
                    rates.append(rate)
                    invalids.append(float(np.mean([float(row['invalid_actions'])
                                                  for row in entries])))
                    solved += sum(int(row['solved']) for row in entries)
                    episodes += count
                result.append({'condition': method, 'seed_rates': rates,
                    'mean_rate': float(np.mean(rates)), 'sd_rate': float(np.std(rates)),
                    'solved': solved, 'episodes': episodes,
                    'mean_invalid_actions': float(np.mean(invalids))})
            return result
        return {
            'title': 'Symmetry transfer results',
            'description': 'Three-seed comparison on eight rotated/reflected versions of the same held-out layouts. The canonicalized table applies the inverse board transform before the policy acts; its results are shown in the canonical frame.',
            'main_title': 'Raw-coordinate test bank',
            'confirmation_title': 'Canonicalized test bank',
            'conditions': summarize_methods('test-episodes.csv'),
            'confirmation': summarize_methods('canonicalized-test-episodes.csv'),
            'total_steps': manifest.get('training_budget_additional_per_seed', 0),
        }
    summary_path = root / 'summary.json'
    if manifest.get('format') != 'route-teacher-bc-ppo-v1' or not summary_path.is_file():
        return summarize_saved_metrics(root)
    episodes = json.loads(summary_path.read_text())
    conditions = []
    for condition in manifest['conditions']:
        entries = [item for item in episodes if item['condition'] == condition]
        if not entries:
            continue
        rates = np.asarray([item['solve_rate'] * 100 for item in entries], dtype=float)
        conditions.append({
            'condition': condition,
            'seed_rates': rates.tolist(),
            'mean_rate': float(rates.mean()),
            'sd_rate': float(rates.std()),
            'solved': int(round(sum(item['solve_rate'] * item['episodes'] for item in entries))),
            'episodes': int(sum(item['episodes'] for item in entries)),
            'mean_invalid_actions': float(np.average(
                [item['mean_invalid_actions'] for item in entries],
                weights=[item['episodes'] for item in entries])),
        })
    replay_path = root / 'route-teacher-replay.json'
    replay = json.loads(replay_path.read_text()) if replay_path.is_file() else {
        'test_scenes': 0, 'replayed_solves': 0, 'invalid_actions': 0,
        'mean_steps': 0.0, 'maximum_steps': 0,
    }
    demos_path = root / 'route-demonstrations.json'
    demos = len(json.loads(demos_path.read_text())) if demos_path.is_file() else 0
    return {'title': 'Route-teacher experiment results',
            'description': 'Held-out test scenes use new certified layouts and random legal starts. Rates are summarized across three PPO seeds.',
            'conditions': conditions, 'planner': replay, 'demonstrations': demos}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        url = urlparse(self.path)
        try:
            if url.path == '/':
                body, kind = PAGE, 'text/html; charset=utf-8'
            elif url.path == '/roots':
                roots = [
                    {'id': root_id, 'name': experiment_metadata(root_path)['label'],
                     'group': experiment_metadata(root_path)['section']}
                    for root_id, root_path in EXPERIMENT_ROOTS.items()
                ]
                body, kind = json.dumps(roots), 'application/json'
            elif url.path == '/runs':
                root = EXPERIMENT_ROOTS.get(parse_qs(url.query).get('root', [''])[0])
                if root is None:
                    self.send_error(400, 'Choose a valid experiment root')
                    return
                body, kind = json.dumps(list_runs(Path(root))), 'application/json'
            elif url.path == '/experiment-summary':
                root = EXPERIMENT_ROOTS.get(parse_qs(url.query).get('root', [''])[0])
                if root is None:
                    self.send_error(400, 'Choose a valid experiment root')
                    return
                root_path = Path(root)
                summary = experiment_summary(root_path)
                if summary is None:
                    summary = {
                        'title': root_path.name.replace('-', ' ').replace('_', ' ').title(),
                        'description': 'No structured evaluation table is available for this run. Expand the detailed report, if present, for recorded findings.',
                        'conditions': [],
                    }
                context = EXPERIMENT_CONTEXT.get(root_path.name)
                if context:
                    summary['question'], summary['importance'] = context
                report_paths = [path for path in
                                (root_path / 'RESULTS.md', root_path / 'report.md')
                                if path.is_file()]
                if root_path.name == 'runs-movement-penalties':
                    extension_report = (root_path.parent / 'runs-movement-penalty-very-high'
                                        / 'RESULTS.md')
                    if extension_report.is_file():
                        report_paths.append(extension_report)
                if report_paths:
                    summary['report'] = html.escape('\n\n---\n\n'.join(
                        path.read_text() for path in report_paths))
                body, kind = json.dumps(summary), 'application/json'
            elif url.path == '/rollout':
                q = parse_qs(url.query)
                root = EXPERIMENT_ROOTS.get(q.get('root', [''])[0])
                if root is None:
                    self.send_error(400, 'Choose a valid experiment root')
                    return
                body = make_playback(Path(root), q['condition'][0], q['seed'][0], q['split'][0],
                                     int(q['index'][0]), q.get('checkpoint', ['best'])[0])
                kind = 'text/html; charset=utf-8'
            else:
                self.send_error(404)
                return
            encoded = body.encode()
            self.send_response(200)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)
        except (ValueError, KeyError, IndexError) as error:
            self.send_error(400, str(error))

    @staticmethod
    def root_label(root_path):
        path = Path(root_path)
        try:
            return path.relative_to(Path.cwd()).as_posix()
        except ValueError:
            return str(path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument(
        '--runs',
        type=Path,
        default=DEFAULT_RUNS,
        help='Experiment root or parent directory containing experiment roots',
    )
    args = parser.parse_args()
    runs_path = args.runs.expanduser().resolve()
    if not runs_path.is_dir():
        parser.error(f'Run directory does not exist: {runs_path}')
    if list_runs(runs_path):
        candidate_roots = [runs_path]
    else:
        candidate_roots = [
            path for path in sorted(runs_path.iterdir(), key=experiment_sort_key)
            if path.is_dir() and list_runs(path)
            and path.name not in MERGED_EXPERIMENT_ROOTS
            and path.name not in HIDDEN_EXPERIMENT_ROOTS
        ]
    if not candidate_roots:
        parser.error(f'No saved policy runs found in {runs_path} or its immediate subdirectories')
    EXPERIMENT_ROOTS = {
        str(index): str(path)
        for index, path in enumerate(candidate_roots)
    }
    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    print(f'Open http://127.0.0.1:{args.port} (Ctrl+C to stop)', flush=True)
    server.serve_forever()
