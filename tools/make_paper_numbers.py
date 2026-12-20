import csv
import json
import math
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'results')
OUT = os.path.join(ROOT, 'paper', 'tables')
SEEDS = (0, 1, 2)
BASELINES = ('hrsegnet_b16', 'unet_mnv4', 'unet_effvit', 'deepcrack', 'unet_r34', 'dlv3p_r50', 'upernet_cnxt', 'segformer_b2',
             'dinov2_s')
SAME = {'a0': 'jac_a0_plain', 'upernet': 'upernet_cnxt', 'segformer': 'segformer_b2'}
NAME = {'hrsegnet_b16': 'HrSegNet-B16', 'unet_mnv4': 'U-Net (MobileNetV4-M)', 'unet_effvit': 'U-Net (EfficientViT-B1)',
        'deepcrack': 'DeepCrack', 'unet_r34': 'U-Net (ResNet-34)', 'dlv3p_r50': 'DeepLabV3+ (ResNet-50)',
        'upernet_cnxt': 'UPerNet (ConvNeXt-T)', 'segformer_b2': 'SegFormer-B2', 'dinov2_s': 'DINOv2-S + light head',
        'cracksam_vitb': 'CrackSAM-LoRA (ViT-B)', 'jac_a0_plain': 'DINOv2-S, our implementation',
        'wall_a0_G1': r'\quad + \ours{}', 'wall_upernet_G1': r'\quad + \ours{}', 'wall_segformer_G1': r'\quad + \ours{}',
        'wall_a0_G0': 'pastes only', 'wall_upernet_G0': 'pastes only', 'wall_segformer_G0': 'pastes only'}
NET_OF = {'wall_a0_G1': 'a0', 'wall_upernet_G1': 'upernet', 'wall_segformer_G1': 'segformer',
          'wall_a0_G0': 'a0', 'wall_upernet_G0': 'upernet', 'wall_segformer_G0': 'segformer'}
NET_NAME = {'a0': 'DINOv2-S', 'upernet': 'UPerNet', 'segformer': 'SegFormer-B2'}

nums = {}


def put(group, net, what, value):
    nums[(group, net, what)] = value


def signed(x, d=3):
    return r'\ensuremath{%+.*f}' % (d, x)


def ci(lo, hi, d=3):
    return r'\ensuremath{[%+.*f, %+.*f]}' % (d, lo, d, hi)


def sci(p):
    if p >= 0.001:
        return f'{p:.2g}'
    m, e = f'{p:.1e}'.split('e')
    return rf'{m} \times 10^{{{int(e)}}}'


def sign_test(w, l):
    n, k = w + l, min(w, l)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def read_csv(path):
    with open(path, newline='') as fh:
        return {r[next(iter(r))]: r for r in csv.DictReader(fh)}


def rule_diffs(stage):
    p = os.path.join(RES, f'wall_rule_{stage}', 'rule.txt')
    if not os.path.isfile(p):
        return None
    out = {}
    pat = re.compile(r'UK 036-100 F1, (\S+)\s+(.+?): ([+-]\d\.\d+)\s+95 % CI \[([+-]\d\.\d+), ([+-]\d\.\d+)\]')
    with open(p) as fh:
        txt = fh.read()
    for net, lab, d, lo, hi in pat.findall(txt):
        lab = re.sub(r'\s*\([^)]*\)', '', lab)
        for b in SAME.values():
            lab = lab.replace(b, 'base')
        lab = lab.replace('baseline', 'base')
        out[net, lab.replace('segformer ', '').strip()] = (float(d), float(lo), float(hi))
    if not out:
        sys.exit(f'{p}: no "UK 036-100 F1 ... 95 % CI" lines found; format changed?')
    out['_passed'] = 'RESULT: PASSED' in txt
    return out


def seed_vals(model, fname, key='f1'):
    v = []
    for s in SEEDS:
        p = os.path.join(RES, f'mc_grouped_{model}_base_s{s}', fname)
        if not os.path.isfile(p):
            return None
        with open(p) as fh:
            v.append(float(json.load(fh)[key]))
    return v


def seed_mean(model, fname, key='f1'):
    v = seed_vals(model, fname, key)
    return None if v is None else sum(v) / len(v)


G = os.path.join(RES, 'analysis_gain')
models = read_csv(os.path.join(G, 'models.csv'))
pairs = {}
with open(os.path.join(G, 'pairs.csv'), newline='') as fh:
    for r in csv.DictReader(fh):
        pairs[r['model']] = r
cost = read_csv(os.path.join(G, 'complexity.csv'))
s15, s7, s16 = rule_diffs('s15'), rule_diffs('s7'), rule_diffs('s16')
if s15 is None or s7 is None:
    sys.exit('results/wall_rule_s15 or s7 missing')
R1 = os.path.join(RES, 'revision_r1')
with open(os.path.join(R1, 'seed_ci.csv'), newline='') as fh:
    seedci = {(r['model'], r['reference']): r for r in csv.DictReader(fh)}
if s16 is None:
    sys.exit('results/wall_rule_s16 missing')
for net, b in SAME.items():
    rule = s16 if net == 'segformer' else s15
    for lab, hi, lo in (('G1 - base', f'wall_{net}_G1', b), ('G1 - G0', f'wall_{net}_G1', f'wall_{net}_G0'),
                        ('G0 - base', f'wall_{net}_G0', b)):
        r = seedci[hi, lo]
        if (net, lab) in rule and abs(rule[net, lab][0] - float(r['gain'])) > 0.0015:
            sys.exit(f'CHECK: {hi} vs {lo}: gain {r["gain"]} in seed_ci.csv, {rule[net, lab][0]} in the rule file')
        rule[net, lab] = (float(r['gain']), float(r['ci2_lo']), float(r['ci2_hi']))
mc = {m: seed_mean(m, 'test_results.json') for m in models}
dais = {m: seed_mean(m, 'test_results_on-Dais2021.json') for m in models}

base_uk = {b: float(models[b]['f1']) for b in BASELINES}
best = max(base_uk, key=base_uk.get)
put('main', 'bestbase', 'ukf1', f'{base_uk[best]:.3f}')
put('main', 'bestbase', 'name', NAME[best])
mcs = [mc[b] for b in BASELINES if mc[b] is not None]
if len(mcs) == len(BASELINES):
    put('main', 'basemc', 'min', f'{min(mcs):.2f}')
    put('main', 'basemc', 'max', f'{max(mcs):.2f}')

if 'jac_a0_plain' in cost and 'dinov2_s' in cost:
    put('cost', 'a0', 'extrahead', f'{float(cost["jac_a0_plain"]["params_m"]) - float(cost["dinov2_s"]["params_m"]):.2f}')

SAM = 'cracksam_vitb'
if SAM in models:
    s = models[SAM]
    put('sam', 'vitb', 'ukf1', f'{float(s["f1"]):.3f}')
    put('sam', 'vitb', 'ukprecision', f'{float(s["precision"]):.2f}')
    put('sam', 'vitb', 'ukrecall', f'{float(s["recall"]):.2f}')
    if mc.get(SAM) is not None:
        put('sam', 'vitb', 'mcf1', f'{mc[SAM]:.3f}')
    if dais.get(SAM) is not None:
        put('sam', 'vitb', 'daisf1', f'{dais[SAM]:.3f}')
        best_dais = max((m for m in models if dais.get(m) is not None), key=lambda m: dais[m])
        put('sam', 'vitb', 'bestdais', 'yes' if best_dais == SAM else 'NO')
    best_rec = max(models, key=lambda m: float(models[m]['recall']))
    put('sam', 'vitb', 'bestrecall', 'yes' if best_rec == SAM else 'NO')
    g1s = [f'wall_{n}_G1' for n in ('a0', 'upernet', 'segformer') if f'wall_{n}_G1' in models]
    if g1s:
        above = all(float(models[g]['f1']) > float(s['f1']) for g in g1s)
        put('sam', 'vitb', 'gonesabove', 'yes' if above else 'NO')
        r = [float(s['fp_px']) / float(models[g]['fp_px']) for g in g1s]
        put('sam', 'vitb', 'fpxmin', f'{min(r):.0f}')
        put('sam', 'vitb', 'fpxmax', f'{max(r):.0f}')
    if SAM in cost:
        put('sam', 'vitb', 'params', f'{float(cost[SAM]["params_m"]):.1f}')
        put('sam', 'vitb', 'gflops', f'{float(cost[SAM]["gflops_512"]):.1f}')

for net in ('a0', 'upernet', 'segformer'):
    g1 = f'wall_{net}_G1'
    rule = s16 if net == 'segformer' else s15
    if g1 not in models or rule is None or (net, 'G1 - base') not in rule:
        continue
    d, lo, hi = rule[net, 'G1 - base']
    put('wall', net, 'ukf1', f'{float(models[g1]["f1"]):.3f}')
    put('wall', net, 'ukrecall', f'{float(models[g1]["recall"]):.2f}')
    put('wall', net, 'ukprecision', f'{float(models[g1]["precision"]):.2f}')
    put('wall', net, 'ukgain', signed(d))
    put('wall', net, 'ukci', ci(lo, hi))
    b = SAME[net]
    if mc.get(g1) is not None and mc.get(b) is not None:
        put('wall', net, 'mcgain', signed(mc[g1] - mc[b]))
    if dais.get(g1) is not None and dais.get(b) is not None:
        put('wall', net, 'daisgain', signed(dais[g1] - dais[b]))
        put('wall', net, 'daisf1', f'{dais[g1]:.3f}')
    if (net, 'G1 - G0') in rule:
        d, lo, hi = rule[net, 'G1 - G0']
        put('wall', net, 'vsgzero', signed(d))
        put('wall', net, 'vsgzeroci', ci(lo, hi))
    for grp, m in (('wall', g1), ('gzero', f'wall_{net}_G0')):
        r = pairs.get(m)
        if r is None:
            continue
        fp, fn = float(r['fp_px_change_pct']), float(r['fn_px_change_pct'])
        put(grp, net, 'fppct', f'{abs(fp):.0f}')
        put(grp, net, 'fnpct', f'{abs(fn):.1f}')
        put(grp, net, 'fndir', 'fell' if fn < 0 else 'rose')
        w, l = int(r['photos_win']), int(r['photos_loss'])
        put(grp, net, 'photowin', str(w))
        put(grp, net, 'photoloss', str(l))
        put(grp, net, 'signp', sci(sign_test(w, l)))
        if grp == 'gzero' and dais.get(m) is not None:
            put('gzero', net, 'daisf1', f'{dais[m]:.3f}')
    if net in ('a0', 'upernet') and (net, 'G2 - G1') in s7:
        d, lo, hi = s7[net, 'G2 - G1']
        put('gate', net, 'vsgone', signed(d))
        put('gate', net, 'vsgoneci', ci(lo, hi))
    if g1 in cost:
        put('cost', net, 'params', f'{float(cost[g1]["params_m"]):.1f}')
        put('cost', net, 'gflops', f'{float(cost[g1]["gflops_512"]):.1f}')
        same = all(round(float(cost[g1][k]), 1) == round(float(cost[b][k]), 1) for k in ('params_m', 'gflops_512')) \
            if b in cost else False
        put('cost', net, 'same', 'yes' if same else 'NO')

X = os.path.join(RES, 'xai_wall')
if os.path.isfile(os.path.join(X, 'wall_summary.csv')):
    for net, r in read_csv(os.path.join(X, 'wall_summary.csv')).items():
        pct = lambda k: f'{100 * float(r[k]):.0f}'
        put('xai', net, 'areanonwall', pct('nonwall_area_share'))
        put('xai', net, 'fanonwall', pct('fa_base_on_nonwall'))
        put('xai', net, 'fanonwallci', f'{pct("fa_base_on_nonwall_lo")}--{pct("fa_base_on_nonwall_hi")}')
        put('xai', net, 'removed', pct('removed_share_of_fa_base'))
        put('xai', net, 'removednonwall', pct('removed_on_nonwall'))
        put('xai', net, 'removednonwallci', f'{pct("removed_on_nonwall_lo")}--{pct("removed_on_nonwall_hi")}')
        put('xai', net, 'enrich', f'{float(r["removed_enrichment"]):.1f}')
        put('xai', net, 'leftnonwall', f'{100 * float(r["fa_g1_on_nonwall"]):.1f}')
        put('xai', net, 'cracknonwall', f'{100 * float(r["crack_on_nonwall"]):.1f}')
if os.path.isfile(os.path.join(X, 'cam_summary.csv')):
    for net, r in read_csv(os.path.join(X, 'cam_summary.csv')).items():
        put('xai', net, 'campx', r['photos'])
        put('xai', net, 'pbase', f'{float(r["p_base"]):.2f}')
        put('xai', net, 'pgone', f'{float(r["p_g1"]):.2f}')
        put('xai', net, 'camnonwall', f'{100 * float(r["base_share_nonwall"]):.0f}')
        put('xai', net, 'camratio', f'{float(r["base_ratio_nonwall"]):.1f}')
        if r.get('base_deletion_auc_median'):
            put('xai', net, 'delmed', f'{float(r["base_deletion_auc_median"]):.2f}')
            put('xai', net, 'delrandmed', f'{float(r["random_deletion_auc_median"]):.2f}')
            put('xai', net, 'delwin', r['photos_cam_better'])
            put('xai', net, 'delp', sci(float(r['sign_test_p'])))

HB = ('hrsegnet_b16', 'unet_mnv4', 'unet_effvit', 'deepcrack', 'unet_r34', 'dlv3p_r50', 'upernet_cnxt', 'segformer_b2',
      'dinov2_s', 'jac_a0_plain', 'cracksam_vitb')
HP = {'a0': ('jac_a0_plain', 'wall_a0_G1'), 'upernet': ('upernet_cnxt', 'wall_upernet_G1'),
      'segformer': ('segformer_b2', 'wall_segformer_G1')}
HX = os.path.join(RES, 'xai_wall_hand3')
if os.path.isfile(os.path.join(HX, 'hand_summary.csv')):
    hs = read_csv(os.path.join(HX, 'hand_summary.csv'))
    with open(os.path.join(HX, 'hand_per_photo.csv'), newline='') as fh:
        hrows = list(csv.DictReader(fh))
    if set(hs) != set(HB) | {g for _, g in HP.values()}:
        sys.exit(f'HAND CHECK: models in hand_summary.csv {sorted(hs)} differ from the expected list')
    tot = lambda m, k: sum(float(q[k]) for q in hrows if q['model'] == m)
    r0 = [q for q in hrows if q['model'] == HB[0] and q['seed'] == '0']
    s0 = lambda k: sum(float(q[k]) for q in r0)
    put('hand', 'all', 'n', f'{len(r0)}')
    put('hand', 'all', 'seeds', hs[HB[0]]['seeds'])
    put('hand', 'all', 'offarea', f'{100 * s0("offwall_px") / s0("px"):.0f}')
    put('hand', 'all', 'crackoff', f'{100 * s0("gt_offwall") / s0("gt_px"):.0f}')
    sh = {m: 100 * float(hs[m]['fa_offwall_share']) for m in hs}
    bs = sorted(sh[m] for m in HB)
    put('hand', 'base', 'min', f'{bs[0]:.0f}')
    put('hand', 'base', 'max', f'{bs[-1]:.0f}')
    put('hand', 'base', 'median', f'{bs[len(bs) // 2]:.0f}')
    put('hand', 'base', 'n', f'{len(bs)}')
    put('hand', 'cracksam', 'offshare', f'{sh["cracksam_vitb"]:.0f}')
    for net, (b, g) in HP.items():
        put('hand', net, 'baseshare', f'{sh[b]:.0f}')
        put('hand', net, 'watshare', f'{sh[g]:.0f}')
        off_b, off_g = tot(b, 'fa_offwall'), tot(g, 'fa_offwall')
        on_b, on_g = tot(b, 'fa') - off_b, tot(g, 'fa') - off_g
        put('hand', net, 'offcut', f'{100 * (1 - off_g / off_b):.0f}')
        put('hand', net, 'oncut', f'{100 * (1 - on_g / on_b):.0f}')
        put('hand', net, 'iou', f'{float(hs[g]["wallmap_nonwall_iou"]):.2f}')
        put('hand', net, 'auroc', f'{float(hs[g]["wallmap_auroc"]):.2f}')
        if not (sh[g] < sh[b] and off_g < off_b and on_g < on_b):
            sys.exit(f'TEXT CHECK: {net} WAT does not have fewer false alarms off and on the wall and a lower off-wall share than its baseline; rewrite sec:res_why')
    with open(os.path.join(HX, 'summary_hand.txt')) as fh:
        mchk = re.search(r'largest difference in predicted pixels ([\d.]+)%', fh.read())
    put('hand', 'all', 'checkpct', f'{float(mchk.group(1)):.1f}' if mchk else '??')
    if not bs[0] > 100 * s0('offwall_px') / s0('px'):
        sys.exit('TEXT CHECK: a baseline has fewer off-wall false alarms than the off-wall area; rewrite the intro sentence')

PUBLISHED = [('YOLOv8x-seg \\citep{zhang2026geometry}', 0.079, 6.2),
             ('YOLOv8x-seg + synthetic cracks \\citep{zhang2026geometry}', 0.117, 4.5)]
PP = os.path.join(RES, 'published_protocol')
pp_models, pp_pairs = {}, {}
if os.path.isfile(os.path.join(PP, 'models.csv')):
    with open(os.path.join(PP, 'models.csv'), newline='') as fh:
        pp_models = {(r['split'], r['model']): r for r in csv.DictReader(fh)}
if os.path.isfile(os.path.join(PP, 'pairs.csv')):
    with open(os.path.join(PP, 'pairs.csv'), newline='') as fh:
        pp_pairs = {(r['split'], r['model']): r for r in csv.DictReader(fh)}
put('pub', 'zhang', 'iou', f'{PUBLISHED[1][1]:.3f}')
put('pub', 'zhang', 'fp', f'{PUBLISHED[1][2]:.1f}')
for net, g1, b in (('a0', 'wall_a0_G1', 'jac_a0_plain'), ('upernet', 'wall_upernet_G1', 'upernet_cnxt')):
    r, rb, p = pp_models.get(('offuk', g1)), pp_models.get(('offuk', b)), pp_pairs.get(('offuk', g1))
    if r is None or rb is None or p is None:
        continue
    put('pub', net, 'iou', f'{float(r["iou"]):.3f}')
    put('pub', net, 'ioubase', f'{float(rb["iou"]):.3f}')
    put('pub', net, 'iousub', f'{float(r["iou_036_100"]):.3f}')
    put('pub', net, 'fp', f'{float(r["fp_pct"]):.2f}')
    put('pub', net, 'fpbase', f'{float(rb["fp_pct"]):.2f}')
    put('pub', net, 'gain', signed(float(p['iou_gain'])))
    put('pub', net, 'gainci', ci(float(p['ci_lo']), float(p['ci_hi'])))
    put('pub', net, 'better', p['photos_better'])
    put('pub', net, 'ratio', f'{float(r["iou"]) / PUBLISHED[1][1]:.1f}')
    put('pub', net, 'abovebase', 'yes' if float(rb['iou']) > PUBLISHED[1][1] else 'NO')

JKEYS = ('joint_fp_rate', 'fp_share_on_joints', 'recall_in_joint_band', 'recall_off_joint')
JROWS = [m for m in ('upernet_cnxt', 'wall_upernet_G0', 'wall_upernet_G1', 'segformer_b2', 'wall_segformer_G0', 'wall_segformer_G1',
                     'jac_a0_plain', 'wall_a0_G0', 'wall_a0_G1', 'dinov2_s', 'cracksam_vitb')
         if seed_vals(m, 'test_results.json', 'joint_fp_rate') is not None]
joint = {m: {k: seed_vals(m, 'test_results.json', k) for k in JKEYS} for m in JROWS}
mean = lambda v: sum(v) / len(v)
dj = {}
for net, b in SAME.items():
    g1 = f'wall_{net}_G1'
    if g1 in joint and b in joint:
        dj[net] = {k: mean(joint[g1][k]) - mean(joint[b][k]) for k in JKEYS}
        put('joint', net, 'fprate', f'{100 * mean(joint[g1]["joint_fp_rate"]):.2f}')
        put('joint', net, 'fpratebase', f'{100 * mean(joint[b]["joint_fp_rate"]):.2f}')
        put('joint', net, 'recj', f'{mean(joint[g1]["recall_in_joint_band"]):.3f}')
        put('joint', net, 'recjbase', f'{mean(joint[b]["recall_in_joint_band"]):.3f}')
        put('joint', net, 'recjgain', signed(dj[net]['recall_in_joint_band']))
if dj:
    put('joint', 'max', 'fpratepp', f'{100 * max(abs(d["joint_fp_rate"]) for d in dj.values()):.2f}')
    put('joint', 'max', 'recj', f'{max(abs(d["recall_in_joint_band"]) for d in dj.values()):.3f}')

D = os.path.join(RES, 'diagnose')
AUD_LAB = os.path.join(D, 'audit_labels_user_2026-12-04.csv')
audit = None
if os.path.isfile(AUD_LAB) and os.path.isfile(os.path.join(D, 'audit_key.csv')):
    with open(os.path.join(D, 'audit_key.csv'), newline='') as fh:
        key = {r['number']: r for r in csv.DictReader(fh)}
    with open(AUD_LAB, newline='') as fh:
        lab = {r['number']: r['label'].strip().lower() for r in csv.DictReader(fh)}
    if set(key) != set(lab) or not set(lab.values()) <= set('cjou'):
        sys.exit(f'AUDIT CHECK: key has {len(key)} regions, labels {len(lab)}, label values {sorted(set(lab.values()))}')
    with open(os.path.join(D, 'audit_summary.json')) as fh:
        found = json.load(fh)['regions_found']
    audit = {}
    for st, tag in (('consensus', 'cons'), ('few', 'few')):
        nb = [k for k in key if key[k]['stratum'] == st]
        cnt = {c: sum(lab[k] == c for k in nb) for c in 'cjou'}
        audit[st] = (len(nb), cnt)
        put('audit', tag, 'n', str(len(nb)))
        put('audit', tag, 'found', str(found[st]))
        for c, w in (('c', 'crack'), ('j', 'joint'), ('o', 'other'), ('u', 'unsure')):
            put('audit', tag, w, str(cnt[c]))
            put('audit', tag, w + 'pct', f'{100 * cnt[c] / len(nb):.0f}')
        put('audit', tag, 'crackmaxpct', f'{100 * (cnt["c"] + cnt["u"]) / len(nb):.0f}')
    cons = [k for k in key if key[k]['stratum'] == 'consensus']
    put('audit', 'cons', 'crackimgs', str(len({key[k]['id'] for k in cons if lab[k] == 'c'})))
    all9 = [k for k in key if int(key[k]['max_votes']) == 9]
    put('audit', 'all9', 'n', str(len(all9)))
    for c, w in (('c', 'crack'), ('j', 'joint'), ('u', 'unsure')):
        put('audit', 'all9', w, str(sum(lab[k] == c for k in all9)))
    put('audit', 'all', 'n', str(len(key)))
    if not audit['consensus'][1]['c'] / audit['consensus'][0] > audit['few'][1]['c'] / audit['few'][0]:
        sys.exit('TEXT CHECK: consensus regions no longer hold more unlabelled cracks than the others; rewrite sec:res_audit')

for net, b in SAME.items():
    g0 = f'wall_{net}_G0'
    d, lo, hi = (s16 if net == 'segformer' else s15)[net, 'G0 - base']
    put('gzero', net, 'ukf1', f'{float(models[g0]["f1"]):.3f}')
    put('gzero', net, 'ukgain', signed(d))
    put('gzero', net, 'ukci', ci(lo, hi))
share = {n: float(seedci[f'wall_{n}_G0', b]['gain']) / float(seedci[f'wall_{n}_G1', b]['gain']) for n, b in SAME.items()}
if not (share['a0'] > 0.85 and share['segformer'] > 0.85 and share['upernet'] < 0.5):
    sys.exit(f'TEXT CHECK: share of the gain by pastes alone {share}; rewrite abstract and sec:res_ablation')
r = seedci['wall_a0_G1', 'dinov2_s']
put('wall', 'a0', 'vslight', signed(float(r['gain'])))
put('wall', 'a0', 'vslightci', ci(float(r['ci2_lo']), float(r['ci2_hi'])))
clear = lambda a, b: float(seedci[a, b]['ci2_lo']) > 0
if not all(clear(f'wall_{n}_G1', b) for n, b in SAME.items()):
    sys.exit('TEXT CHECK: a gain of WAT is no longer above zero with the seeds included; rewrite abstract and results')
if [n for n, b in SAME.items() if clear(f'wall_{n}_G0', b)] != ['segformer']:
    sys.exit('TEXT CHECK: pastes only vs plain is no longer clear on SegFormer alone; rewrite sec:res_ablation')
if [n for n in SAME if clear(f'wall_{n}_G1', f'wall_{n}_G0')] != ['upernet']:
    sys.exit('TEXT CHECK: the wall output is no longer clear on UPerNet alone; rewrite sec:res_ablation')

cm = read_csv(os.path.join(R1, 'crack_models.csv'))
with open(os.path.join(R1, 'crack_pairs.csv'), newline='') as fh:
    cp = {(r['model'], r['reference']): {k: (v if k in ('model', 'reference') else float(v)) for k, v in r.items()}
          for r in csv.DictReader(fh)}
with open(os.path.join(R1, 'summary_crack.txt')) as fh:
    mw = re.search(r'wide = max width > ([\d.]+) px', fh.read())
with open(os.path.join(R1, 'crack_per_photo.csv'), newline='') as fh:
    ncr = sum(int(r['cracks']) for r in csv.DictReader(fh) if r['model'] == 'wall_a0_G1' and r['seed'] == '0')
put('crack', 'all', 'n', str(ncr))
put('crack', 'all', 'width', mw.group(1))
pc = lambda x: f'{100 * float(x):.0f}'
pts = lambda x: 100 * float(x)
for net, b in SAME.items():
    g1, g0 = f'wall_{net}_G1', f'wall_{net}_G0'
    for tag, m in (('', g1), ('base', b), ('gz', g0)):
        put('crack', net, 'found' + tag, pc(cm[m]['found_share']))
        put('crack', net, 'fareg' + tag, f'{float(cm[m]["fa_regions_per_photo"]):.1f}')
        put('crack', net, 'ap' + tag, f'{float(cm[m]["ap"]):.3f}')
    p = cp[g1, b]
    put('crack', net, 'founddiff', signed(pts(p['found_share_diff']), 1))
    put('crack', net, 'foundci', ci(pts(p['found_ci_lo']), pts(p['found_ci_hi']), 1))
    put('crack', net, 'faregpct', f'{abs(p["fa_regions_change_pct"]):.0f}')
    put('crack', net, 'faregdiff', signed(p['fa_regions_diff'], 1))
    put('crack', net, 'faregci', ci(p['fa_ci_lo'], p['fa_ci_hi'], 1))
    put('crack', net, 'sec', f'{float(cm[g1]["sec_per_photo_median"]):.1f}')
WATS = [f'wall_{n}_G1' for n in SAME]
for w in ('wide', 'thin'):
    v = [100 * float(cm[m][f'{w}_found_share']) for m in WATS]
    put('crack', 'all', w + 'min', f'{min(v):.0f}')
    put('crack', 'all', w + 'max', f'{max(v):.0f}')
v = [abs(cp[f'wall_{n}_G1', b]['fa_regions_change_pct']) for n, b in SAME.items()]
put('crack', 'all', 'faregmin', f'{min(v):.0f}')
put('crack', 'all', 'faregmax', f'{max(v):.0f}')
v = [float(cm[m]['sec_per_photo_median']) for m in WATS]
put('crack', 'all', 'secmin', f'{min(v):.1f}')
put('crack', 'all', 'secmax', f'{max(v):.1f}')
if any(cp[f'wall_{n}_G1', b]['fa_regions_diff'] >= 0 for n, b in SAME.items()) \
        or [n for n, b in SAME.items() if cp[f'wall_{n}_G1', b]['fa_ci_hi'] < 0] != ['upernet', 'segformer']:
    sys.exit('TEXT CHECK: fewer false-alarm regions with WAT is no longer clear on UPerNet and SegFormer only; rewrite sec:res_crack')
if [n for n, b in SAME.items() if cp[f'wall_{n}_G1', b]['found_ci_lo'] > 0] != ['a0'] \
        or any(cp[f'wall_{n}_G1', b]['found_ci_hi'] < 0 for n, b in SAME.items()):
    sys.exit('TEXT CHECK: share of cracks found: text says higher on DINOv2, no clear change elsewhere; rewrite sec:res_crack')
if not all(float(cm[f'wall_{n}_G1']['ap']) > float(cm[b]['ap']) for n, b in SAME.items()):
    sys.exit('TEXT CHECK: average precision no longer rises on all networks; rewrite sec:res_crack')
if [n for n in SAME if cp[f'wall_{n}_G1', f'wall_{n}_G0']['fa_ci_lo'] > 0] != ['a0'] \
        or any(cp[f'wall_{n}_G1', f'wall_{n}_G0']['fa_regions_diff'] <= 0 for n in SAME):
    sys.exit('TEXT CHECK: pastes only vs WAT, false-alarm regions changed; rewrite sec:res_ablation')

T2 = os.path.join(RES, 'two_stage_soft')
NET2 = {'DINOv2-S': 'a0', 'UPerNet': 'upernet', 'SegFormer-B2': 'segformer'}
MV = {'masked_r0': 'mask', 'masked_r1pct': 'mask, widened', 'masked_soft': 'gentle mask', 'masked_soft_r1pct': 'gentle mask, widened'}
tm, tp_ = {}, {}
with open(os.path.join(T2, 'models.csv'), newline='') as fh:
    for r in csv.DictReader(fh):
        tm[NET2[r['net']], r['variant']] = r
with open(os.path.join(T2, 'pairs.csv'), newline='') as fh:
    for r in csv.DictReader(fh):
        tp_[NET2[r['net']], r['model'], r['reference']] = (float(r['f1_gain']), float(r['ci_lo']), float(r['ci_hi']))
if any(float(tm[n, v]['f1']) >= float(tm[n, 'plain']['f1']) for n in SAME for v in MV):
    sys.exit('TEXT CHECK: a masked network is no longer below its plain version; rewrite sec:res_mask')
if any(tp_[n, 'WAT', v][1] <= 0 for n in SAME for v in MV):
    sys.exit('TEXT CHECK: WAT is no longer clearly above every masked network; rewrite sec:res_mask')
if sorted({n for n in SAME for v in MV if tp_[n, v, 'plain'][2] < 0}) != ['upernet']:
    sys.exit('TEXT CHECK: the loss by masking is no longer clear on UPerNet alone; rewrite sec:res_mask')
g = [tp_[n, 'WAT', v][0] for n in SAME for v in MV]
put('mask', 'all', 'watmin', f'{min(g):.2f}')
put('mask', 'all', 'watmax', f'{max(g):.2f}')
for n in SAME:
    f = [float(tm[n, v]['f1']) for v in MV]
    put('mask', n, 'fmin', f'{min(f):.3f}')
    put('mask', n, 'fmax', f'{max(f):.3f}')
    put('mask', n, 'plain', f'{float(tm[n, "plain"]["f1"]):.3f}')
with open(os.path.join(T2, 'per_photo.csv'), newline='') as fh:
    q0 = [r for r in csv.DictReader(fh) if r['model'] == 'jac_a0_plain' and r['seed'] == '0']
for k, tag in (('r0', 'hard'), ('soft_r1pct', 'softwide')):
    put('mask', 'all', 'out' + tag, f'{100 * sum(float(r["gt_out_" + k]) for r in q0) / sum(float(r["gt"]) for r in q0):.0f}')
    put('mask', 'all', 'lost' + tag, str(sum(float(r['gt_out_' + k]) > 0.9 * float(r['gt']) for r in q0)))
with open(os.path.join(T2, 'summary.txt')) as fh:
    txt = fh.read()
put('mask', 'all', 'sec', re.search(r'parser: ([\d.]+) s / photo', txt).group(1))
put('mask', 'all', 'handiou', f'{float(re.search(r"parser non-masonry IoU ([0-9.]+)", txt).group(1)):.2f}')

FNDIR = {('wall', 'a0'): 'fell', ('wall', 'upernet'): 'fell', ('wall', 'segformer'): 'rose',
         ('gzero', 'a0'): 'rose', ('gzero', 'upernet'): 'rose', ('gzero', 'segformer'): 'rose'}
for (grp, net, what), v in nums.items():
    if what == 'fndir' and (grp, net) in FNDIR and v != FNDIR[grp, net]:
        sys.exit(f'TEXT CHECK: missed pixels of {grp}/{net} {v}; main.tex says the opposite, rewrite the sentence')
    if grp == 'cost' and what == 'same' and v != 'yes':
        sys.exit(f'TEXT CHECK: cost of {net} differs from its baseline; main.tex says it is unchanged')
    if grp == 'pub' and what == 'abovebase' and v != 'yes':
        sys.exit(f'TEXT CHECK: our {net} baseline no longer beats the published IoU; rewrite sec:res_published')
    if grp == 'sam' and what in ('bestdais', 'bestrecall', 'gonesabove') and v != 'yes':
        sys.exit(f'TEXT CHECK: CrackSAM {what} is no longer true; rewrite the CrackSAM sentences in main.tex')

os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, 'numbers_wall.tex'), 'w') as fh:
    fh.write('% generated by tools/make_paper_numbers.py, do not edit\n\\makeatletter\n')
    fh.write('\\providecommand{\\res}[3]{\\@ifundefined{res@#1@#2@#3}{\\textbf{??}}{\\@nameuse{res@#1@#2@#3}}}\n')
    for (g, n, w), v in sorted(nums.items()):
        fh.write(f'\\@namedef{{res@{g}@{n}@{w}}}{{{v}}}\n')
    fh.write('\\makeatother\n')

def row(m, delta=None):
    r = models[m]
    f = lambda x: '--' if x is None else f'{x:.3f}'
    p = cost.get(m, {}).get('params_m')
    cells = [NAME.get(m, m), '--' if p is None else f'{float(p):.1f}', f(mc.get(m)), f(dais.get(m)),
             f'{float(r["f1"]):.3f} $\\pm$ {float(r["f1_sd"]):.3f}', f'{float(r["precision"]):.3f}', f'{float(r["recall"]):.3f}',
             '' if delta is None else f'{signed(delta[0])} {ci(delta[1], delta[2])}']
    return ' & '.join(cells) + r' \\'


L = [r'\begin{table}[t]', r'\centering',
     r'\caption{Results on the grouped split (mean over three seeds). The threshold comes from the MCrack1300 validation images. UK: '
     r'photographs 36--100 (F1 $\pm$ standard deviation over seeds, precision P, recall R). $\Delta$: F1 difference on the UK '
     r'photographs to the same network without \ours{}, with 95\% confidence interval (bootstrap over photograph blocks and seeds).}',
     r'\label{tab:main}', r'\begin{adjustbox}{max width=\textwidth}', r'\begin{tabular}{lrrrcrrl}', r'\toprule',
     r'Model & Params (M) & MC F1 & Dais F1 & UK F1 & UK P & UK R & $\Delta$ UK F1 [95\% CI] \\', r'\midrule']
others = [b for b in BASELINES if b not in SAME.values() and b != 'dinov2_s']
L += [row(b) for b in sorted(others, key=lambda b: float(models[b]['f1']))]
if 'cracksam_vitb' in models:
    L.append(row('cracksam_vitb'))
L.append(row('dinov2_s'))
for net in ('a0', 'upernet', 'segformer'):
    g1, b = f'wall_{net}_G1', SAME[net]
    rule = s16 if net == 'segformer' else s15
    L += [r'\midrule', row(b)]
    if g1 in models and rule is not None and (net, 'G1 - base') in rule:
        L.append(row(g1, rule[net, 'G1 - base']))
L += [r'\bottomrule', r'\end{tabular}', r'\end{adjustbox}', r'\end{table}']
with open(os.path.join(OUT, 'main_table.tex'), 'w') as fh:
    fh.write('% generated by tools/make_paper_numbers.py, do not edit\n' + '\n'.join(L) + '\n')

L = [r'\begin{table}[t]', r'\centering',
     r'\caption{Where the gain on the UK photographs 36--100 comes from: change against the same network without any non-wall '
     r'training (pixel counts pooled over three seeds; confidence interval over photograph blocks and seeds). Better / worse: photographs whose F1 rose / fell; $p$: two-sided sign test.}',
     r'\label{tab:gain}', r'\begin{adjustbox}{max width=\textwidth}', r'\begin{tabular}{lllrrrrrl}', r'\toprule',
     r'Network & Version & $\Delta$ F1 [95\% CI] & $\Delta$ P & $\Delta$ R & False-alarm px & Missed px & Better / worse & $p$ \\', r'\midrule']
for net in ('a0', 'upernet', 'segformer'):
    rows = [m for m in (f'wall_{net}_G0', f'wall_{net}_G1') if m in pairs]
    for i, m in enumerate(rows):
        r = pairs[m]
        L.append(' & '.join([NET_NAME[net] if i == 0 else '', NAME[m].replace(r'\quad + ', ''),
                             (lambda t: f'{signed(t[0])} {ci(t[1], t[2])}')((s16 if net == 'segformer' else s15)[net, 'G0 - base' if m.endswith('G0') else 'G1 - base']),
                             signed(float(r['precision_gain'])), signed(float(r['recall_gain'])),
                             r'\ensuremath{%+.0f}\%%' % float(r['fp_px_change_pct']),
                             r'\ensuremath{%+.1f}\%%' % float(r['fn_px_change_pct']),
                             f'{r["photos_win"]} / {r["photos_loss"]}',
                             f'${sci(sign_test(int(r["photos_win"]), int(r["photos_loss"])))}$']) + r' \\')
L += [r'\bottomrule', r'\end{tabular}', r'\end{adjustbox}', r'\end{table}']
with open(os.path.join(OUT, 'gain_table.tex'), 'w') as fh:
    fh.write('% generated by tools/make_paper_numbers.py, do not edit\n' + '\n'.join(L) + '\n')

L = [r'\begin{table}[t]', r'\centering',
     r'\caption{Results per crack on the UK photographs 36--100 (three seeds). Crack: connected labelled region of at least 30 '
     r'pixels; found: a predicted pixel lies within 5 pixels of it; wide / thin: above / up to the median width of all labelled '
     r'cracks (' + mw.group(1) + r' pixels). False-alarm regions: predicted regions of at least 30 pixels without a labelled crack within '
     r'5 pixels, per photograph, with the change against the plain network (95\% confidence interval over photograph blocks and '
     r'seeds). AP: average precision over all pixels.}',
     r'\label{tab:crack}', r'\begin{adjustbox}{max width=\textwidth}', r'\begin{tabular}{llrrrrlr}', r'\toprule',
     r' & & \multicolumn{3}{c}{Cracks found (\%)} & \multicolumn{2}{c}{False-alarm regions} & \\',
     r'Network & Version & all & wide & thin & per photo & change [95\% CI] & AP \\', r'\midrule']
for j, (net, b) in enumerate(SAME.items()):
    if j:
        L.append(r'\midrule')
    for i, (m, nm) in enumerate(((b, 'plain'), (f'wall_{net}_G0', 'pastes only'), (f'wall_{net}_G1', r'\ours{}'))):
        r, p = cm[m], cp.get((m, b))
        L.append(' & '.join([NET_NAME[net] if i == 0 else '', nm] + [f'{100 * float(r[k]):.1f}' for k in
                             ('found_share', 'wide_found_share', 'thin_found_share')]
                            + [f'{float(r["fa_regions_per_photo"]):.1f}',
                               '' if p is None else f'{signed(p["fa_regions_diff"], 1)} {ci(p["fa_ci_lo"], p["fa_ci_hi"], 1)}',
                               f'{float(r["ap"]):.3f}']) + r' \\')
L += [r'\bottomrule', r'\end{tabular}', r'\end{adjustbox}', r'\end{table}']
with open(os.path.join(OUT, 'crack_table.tex'), 'w') as fh:
    fh.write('% generated by tools/make_paper_numbers.py, do not edit\n' + '\n'.join(L) + '\n')

L = [r'\begin{table}[t]', r'\centering',
     r'\caption{Masking the plain networks with a pretrained scene parser, compared with \ours{} (UK photographs 36--100, mean over '
     r'three seeds). Mask: only regions parsed as masonry are kept; gentle mask: only the 24 classes that \ours{} pastes are removed '
     r'(added after the first result, in favour of masking); widened: by 1\% of the long side of the photograph. Last column: F1 of '
     r'\ours{} minus F1 of the row, with 95\% confidence interval over photograph blocks and seeds. The plain networks were run again '
     r'for this table, so their scores can differ from Table~\ref{tab:main} in the third decimal.}',
     r'\label{tab:mask}', r'\begin{adjustbox}{max width=\textwidth}', r'\begin{tabular}{llrrrl}', r'\toprule',
     r'Network & Version & P & R & F1 & \ours{} $-$ row [95\% CI] \\', r'\midrule']
for j, (net, b) in enumerate(SAME.items()):
    if j:
        L.append(r'\midrule')
    for i, (v, nm) in enumerate([('plain', 'plain')] + [(k, '+ ' + x) for k, x in MV.items()] + [('WAT', r'\ours{}')]):
        r = tm[net, v]
        q = (s16 if net == 'segformer' else s15)[net, 'G1 - base'] if v == 'plain' else tp_.get((net, 'WAT', v))
        L.append(' & '.join([NET_NAME[net] if i == 0 else '', nm] + [f'{float(r[k]):.3f}' for k in ('precision', 'recall', 'f1')]
                            + ['' if q is None else f'{signed(q[0])} {ci(q[1], q[2])}']) + r' \\')
L += [r'\bottomrule', r'\end{tabular}', r'\end{adjustbox}', r'\end{table}']
with open(os.path.join(OUT, 'mask_table.tex'), 'w') as fh:
    fh.write('% generated by tools/make_paper_numbers.py, do not edit\n' + '\n'.join(L) + '\n')

def jcell(v, pct):
    m, k = mean(v), (100 if pct else 1)
    sd = (sum((x - m) ** 2 for x in v) / (len(v) - 1)) ** 0.5
    return f'{k * m:.2f} $\\pm$ {k * sd:.2f}' if pct else f'{m:.3f} $\\pm$ {sd:.3f}'


L = [r'\begin{table}[t]', r'\centering',
     r'\caption{Mortar joints on the MCrack1300 test images (mean $\pm$ standard deviation over three seeds). Joint false alarms: '
     r'predicted crack pixels on uncracked joint pixels, as a share of all uncracked joint pixels; share of false alarms on '
     r'joints; recall on crack pixels inside and outside the joint band.}',
     r'\label{tab:joint}', r'\begin{adjustbox}{max width=\textwidth}', r'\begin{tabular}{lcccc}', r'\toprule',
     r'Model & Joint false alarms (\%) & False alarms on joints (\%) & Recall in joints & Recall off joints \\', r'\midrule']
prev = None
for m in JROWS:
    grp = NET_OF.get(m, {v: k for k, v in SAME.items()}.get(m, m))
    if prev is not None and grp != prev:
        L.append(r'\midrule')
    prev = grp
    nm = r'\quad + pastes only' if m in ('wall_a0_G0', 'wall_upernet_G0', 'wall_segformer_G0') else NAME.get(m, m)
    L.append(' & '.join([nm, jcell(joint[m]['joint_fp_rate'], True), jcell(joint[m]['fp_share_on_joints'], True),
                         jcell(joint[m]['recall_in_joint_band'], False), jcell(joint[m]['recall_off_joint'], False)]) + r' \\')
L += [r'\bottomrule', r'\end{tabular}', r'\end{adjustbox}', r'\end{table}']
with open(os.path.join(OUT, 'joint_table.tex'), 'w') as fh:
    fh.write('% generated by tools/make_paper_numbers.py, do not edit\n' + '\n'.join(L) + '\n')

if ('offuk', 'wall_a0_G1') in pp_models:
    L = [r'\begin{table}[t]', r'\centering',
         r'\caption{Comparison with published results under the protocol of Zhang et al.~\citep{zhang2026geometry}: training on the published '
         r'MCrack1300 split (1000 / 150 / 150 images), test on all 100 UK photographs at full resolution; crack IoU and FP (share of '
         r'crack-free pixels marked as crack) per photograph, averaged with equal weight; mean over three seeds. Published rows: values '
         r'as reported. Ours: threshold from the MCrack1300 validation images. $\Delta$ IoU: 95\% confidence interval from a '
         r'bootstrap over photographs, with the IoU of each photograph averaged over seeds, as in that study; unlike the F1 intervals '
         r'of Tables~\ref{tab:main} and \ref{tab:gain}, it does not include the variation between seeds. '
         r'Photographs 1--30 were seen during our development; '
         r'the last column uses only photographs 36--100, after the development photographs and a gap of five.}',
         r'\label{tab:published}', r'\begin{adjustbox}{max width=\textwidth}', r'\begin{tabular}{lcccc}', r'\toprule',
         r'Model & IoU & FP (\%) & $\Delta$ IoU [95\% CI] & IoU, photos 36--100 \\', r'\midrule']
    L += [f'{n} & {iou:.3f} & {fp:.1f} & & -- \\\\' for n, iou, fp in PUBLISHED]
    for g1, b in (('wall_a0_G1', 'jac_a0_plain'), ('wall_upernet_G1', 'upernet_cnxt')):
        if ('offuk', g1) not in pp_models or ('offuk', b) not in pp_models:
            continue
        L.append(r'\midrule')
        for m in (b, g1):
            r = pp_models['offuk', m]
            p = pp_pairs.get(('offuk', m))
            d = '' if p is None else f'{signed(float(p["iou_gain"]))} {ci(float(p["ci_lo"]), float(p["ci_hi"]))}'
            L.append(' & '.join([NAME.get(m, m), f'{float(r["iou"]):.3f} $\\pm$ {float(r["iou_sd"]):.3f}',
                                 f'{float(r["fp_pct"]):.2f}', d, f'{float(r["iou_036_100"]):.3f}']) + r' \\')
    L += [r'\bottomrule', r'\end{tabular}', r'\end{adjustbox}', r'\end{table}']
    with open(os.path.join(OUT, 'published_table.tex'), 'w') as fh:
        fh.write('% generated by tools/make_paper_numbers.py, do not edit\n' + '\n'.join(L) + '\n')

if audit is not None:
    L = [r'\begin{table}[t]', r'\centering',
         r'\caption{Check of the labels: isolated regions in the joint band of the MCrack1300 test images that baselines marked as '
         r'crack but the label does not (at least 30 pixels), judged by eye by the author without seeing the stratum (one pass). '
         r'Consensus: marked by at least five of the nine baselines (all such regions); few: marked by at most four (random sample). '
         r'Counts with percentages of the row.}',
         r'\label{tab:audit}', r'\begin{tabular}{lrrrrr}', r'\toprule',
         r'Regions & $n$ & Crack & Joint & Other damage & Unsure \\', r'\midrule']
    for st, nm in (('consensus', 'Consensus ($\\geq 5$ of 9)'), ('few', 'Few ($\\leq 4$ of 9)')):
        n_, cnt = audit[st]
        L.append(' & '.join([nm, str(n_)] + [f'{cnt[c]} ({100 * cnt[c] / n_:.0f}\\%)' for c in 'cjou']) + r' \\')
    L += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    with open(os.path.join(OUT, 'audit_table.tex'), 'w') as fh:
        fh.write('% generated by tools/make_paper_numbers.py, do not edit\n' + '\n'.join(L) + '\n')

print(f'{len(nums)} numbers -> paper/tables/numbers_wall.tex; main_table.tex, gain_table.tex, joint_table.tex, published_table.tex, '
      f'audit_table.tex')
for k, v in sorted(nums.items()):
    print('  ' + '/'.join(k), '=', v)
missing = [m for m in ('cracksam_vitb', 'wall_segformer_G1') if m not in models]
print('not yet in the tables (runs or gain analysis pending):', ', '.join(missing) or 'none')
print('rule s16:', 'missing' if s16 is None else ('PASSED' if s16['_passed'] else 'FAILED'))
