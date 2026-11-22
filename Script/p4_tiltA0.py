"""Round 1 of ALTERNATIVE_MODEL.md v4. Run --selftest or --rung L0."""
# Round 1 choices: omit R0, MI and the second start. Use fixed-seed synthetic
# inputs, symmetric finite differences for ST1 and a forced denominator for ST4.
# Count LM step attempts; check the final iterate at the cap. Reject bad trials;
# code 7 takes precedence for a finite pole. Exhausted damping gives code 6.
# R4 uses the same damping schedule with strict decrease and keeps its last
# iterate. Ties take R4. Use R4 alone where no rung was accepted. An unusable
# seed fails V7. Report raw R4 and the selected floor separately.
# Report zero separately from the radial bins, with linear P95 and failed gaze
# errors sorted as infinity. Use point norms for remainder RMS/MAX and report
# gaze differences as signed RMS/MAX deltas. Log loader heartbeats at most once per minute.
import sys
sys.dont_write_bytecode = True

import argparse
from contextlib import redirect_stderr
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import stat
from time import monotonic
from types import SimpleNamespace

for thread_var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                   'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[thread_var] = '1'

import numpy as np
from p4_a0_gazepoly import accommodation_input, accommodation_states, design, BIN_NAMES
from p4_a0_ninept5 import load_shard, joint, NODES, EIGHT
from p4_accom_test import polynomial_fit, require, NumericalFailure
from p4_final import plain
from p4_termwise_test import TERMS3, ALLOWED, camera_constants

OUT = Path(__file__).absolute().parents[1] / 'runs' / 'p4_tiltA0'
FILES = {'L0': ('summary_L0.txt', 'progress_L0.log', 'constants_L0.json'),
         'selftest': ('summary_selftest.txt', 'progress_selftest.log')}
LABEL = ('noise-free design traces; A = 0 D only; eight ring points only; '
         'ground-truth gaze used for calibration inputs and scoring only; development data, not fresh validation')
TURN, WMAX, ZERO = np.pi / 180, 12.5, 5100
GRAD, POLE, DAMPING, REJECTIONS = 1e-10, .1, 1e-10, 18
FIT_LIMIT, INVERSE_LIMIT, R4_LIMIT = 200, 50, 10
H0, Q0 = 2.591651929169045, -.030048720379678887
ORIGIN = np.array([0., -5.551115123125783e-17])
SCALE = np.array([6.9304104979129635, 6.871249659937712])
CAM = joint.K1 / joint.F**2, joint.K2 / joint.F**4
PLACEMENTS = ('P', 'S')
PARITY = ('even_odd', 'odd_even', 'odd_odd')
CODES = (0, 1, 5, 6, 7)
DIAG = np.array([(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1),
                 (-1, -1), (-1, 1), (1, -1), (1, 1)])
DIAG_IDS = (50 - 50*DIAG[:, 1])*101 + 50 + 50*DIAG[:, 0]
MODE_NAMES = ('Tx', 'Ty', 'M', 'S+', 'Sx', 'Omega', 'Kx', 'Ky', 'B', 'Pi_x', 'Pi_y')
SUFFIX = '; FL remains the default'
INVALID = 'TILT-A0 L0: INVALID RUN' + SUFFIX

LINEAR = ((TERMS3.index((1, 0)), TERMS3.index((0, 1))), (0, 1))
MASK = np.zeros((10, 2), bool)
B1 = np.zeros((10, 2))
for name, value in dict(a_x=-12.6161413922, c30=.00971792148118, c12=.109410571639,
                        a_y=-12.5083151466, c21=-.194976150448, c03=.00969049517256).items():
    term, axis = ALLOWED[name]
    index = TERMS3.index(term), axis
    MASK[index], B1[index] = True, value
TILT = np.zeros((10, 2))
TILT[LINEAR] = WMAX
L0 = dict(names=('b',), tied=np.zeros((6, 1)), fixed=TILT[MASK], kappa=0.)

def options(argv):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--selftest', action='store_true')
    mode.add_argument('--rung', choices=('L0',))
    return parser.parse_args(argv)

def guard():
    targets = [OUT / name for names in FILES.values() for name in names]
    for path in (OUT, *OUT.parents, *targets):
        require(path.resolve() == path.absolute(), f'Redirected output: {path}')
        if path.exists() or path.is_symlink():
            info = path.lstat()
            require(not path.is_symlink() and not getattr(info, 'st_file_attributes', 0) & 0x400,
                    f'Output reparse point: {path}')
            ok = stat.S_ISREG(info.st_mode) and info.st_nlink == 1 if path in targets else path.is_dir()
            require(ok, f'Invalid output target: {path}')

def encode(value, **kwargs):
    return json.dumps(plain(value), allow_nan=False, **kwargs)

def tilt(w):
    return (w / WMAX) * TILT[LINEAR]

def rotation(w):
    beta, alpha = np.moveaxis(w * np.array([TURN, -TURN]), -1, 0)
    cb, sb, ca, sa = np.cos(beta), np.sin(beta), np.cos(alpha), np.sin(alpha)
    return np.stack((np.stack((cb, np.zeros_like(cb), sb), -1),
                     np.stack((sa*sb, ca, -sa*cb), -1),
                     np.stack((-ca*sb, sa, ca*cb), -1)), -2)

def transform(nodes, w, b, kappa):
    rot = rotation(w)
    b, kappa = np.asarray(b), np.asarray(kappa)
    v = nodes @ rot[..., :, :2].swapaxes(-1, -2) + b[..., None, None]*rot[..., None, :, 2]
    denominator = 1 + kappa[..., None]*(v[..., 2] - b[..., None])
    return v[..., :2] / denominator[..., None], denominator

def camera(z, coeff=CAM):
    s = np.sum(z*z, axis=-1)
    return z*(1 + coeff[0]*s + coeff[1]*s*s)[..., None]

def sensor(z, placement, c, coeff):
    return c + (camera(z, coeff) if placement == 'P' else z)

def forward(nodes, placement, c, w, b, kappa=L0['kappa'], coeff=CAM):
    z, denominator = transform(nodes, tilt(w), b, kappa)
    return sensor(z, placement, c, coeff), denominator

def complex_jac(fun, p):
    columns = []
    for j in range(p.shape[-1]):
        h = 1e-20*np.maximum(1., abs(p[:, j]))
        probe = p.astype(complex)
        probe[:, j] += 1j*h
        columns.append(np.imag(fun(probe)) / h[:, None])
    return np.stack(columns, axis=-1)

def factor(jac):
    if jac.shape[-1] == 1:
        u, s, vt, scales, info = joint.scaled_svd(jac[0])
        return u[None], s[None], vt[None], scales[None], np.array([info['full_rank']])
    scales = np.linalg.norm(jac, axis=1)
    u, s, vt = np.linalg.svd(jac/scales[:, None, :], full_matrices=False)
    good = (s[:, -1] > s[:, 0]*max(jac.shape[1:])*joint.EPS) & (s[:, -1]*joint.COND >= s[:, 0])
    return u, s, vt, scales, good


@np.errstate(over='ignore', divide='ignore', invalid='ignore')
def solve(evaluate, initial, limit, refine=False):
    """Independent column-scaled LM problems, with vectorized active states."""
    p = initial.copy()
    code = np.full(len(p), -1, int)
    iterations = np.zeros(len(p), int)
    rms = np.full(len(p), np.nan)
    for step in range(limit + 1):
        ids = np.flatnonzero(code == -1)
        if not len(ids):
            break
        r, d = evaluate(p[ids], ids)
        d = d.reshape(len(ids), -1)
        finite_d = np.isfinite(d).all(axis=1)
        finite = np.isfinite(r).all(axis=1) & finite_d
        pole = finite_d & (d.min(axis=1) < POLE) & (not refine)
        code[ids[~finite & ~pole]], code[ids[pole]] = 1, 7
        keep = finite & ~pole
        ids, r = ids[keep], r[keep]
        if not len(ids):
            continue
        jac = complex_jac(lambda trial: evaluate(trial, ids)[0], p[ids])
        norms = np.linalg.norm(jac, axis=1)
        finite = np.isfinite(norms).all(axis=1)
        nonzero = (norms > 0).all(axis=1)
        code[ids[~finite]], code[ids[finite & ~nonzero]] = 1, 5
        keep = finite & nonzero
        ids, r, jac = ids[keep], r[keep], jac[keep]
        if not len(ids):
            continue
        u, s, vt, scales, good = factor(jac)
        gradient = np.einsum('nij,ni->nj', jac/scales[:, None, :], r)
        gamma = np.max(abs(gradient), axis=1)/np.maximum(1., s[:, 0]*np.linalg.norm(r, axis=1))
        done = good & (gamma <= GRAD)
        code[ids[~good]], code[ids[done]] = 5, 0
        rms[ids[done]] = np.sqrt(2*np.mean(r[done]**2, axis=1))
        pending = good & ~done
        if step == limit:
            code[ids[pending]] = 6
            break
        ids, r, u, s, vt, scales = (item[pending] for item in (ids, r, u, s, vt, scales))
        iterations[ids] += 1
        projected = np.einsum('nij,ni->nj', u, r)
        current_cost = np.sum(r*r, axis=1)
        damping = DAMPING*s[:, :1]**2
        retry = np.arange(len(ids))
        for _ in range(REJECTIONS):
            if not len(retry):
                break
            sj = s[retry]
            weights = -sj/(sj**2 + damping[retry])*projected[retry]
            delta = np.einsum('nji,nj->ni', vt[retry], weights)/scales[retry]
            trial = p[ids[retry]] + delta
            trial_r, d = evaluate(trial, ids[retry])
            d = d.reshape(len(retry), -1)
            cost = np.sum(trial_r*trial_r, axis=1)
            lower = cost < current_cost[retry] if refine else cost <= current_cost[retry]
            safe = np.isfinite(d).all(axis=1) & (refine | (d >= POLE).all(axis=1))
            take = lower & safe & np.isfinite(cost) & np.isfinite(trial).all(axis=1)
            p[ids[retry[take]]] = trial[take]
            retry = retry[~take]
            damping[retry] *= 10
        code[ids[retry]] = 6
    return p, code, iterations, rms


def fit(nodes, placement, c, w, x, start):
    def evaluate(params, ids):
        predicted, d = forward(nodes, placement, c, w, params[:, 0, None])
        return (predicted-x).reshape(len(params), -1), d

    initial = np.array([[start]])
    p, code, iterations, _ = solve(evaluate, initial, FIT_LIMIT)
    r, d = evaluate(p, None)
    require(np.isfinite(r).all() and np.isfinite(p).all(), 'Nonfinite L0 fit')
    jac = complex_jac(lambda trial: evaluate(trial, None)[0], p)[0]
    require(np.isfinite(jac).all(), 'Nonfinite L0 Jacobian')
    record = dict(starts=[[start]], b_mm=p[0, 0], Phi_mm2=np.sum(r*r), iterations=iterations[0],
                  solver_code=code[0], rank=0, condition=np.inf, gamma=np.inf,
                  singular_values=[0.], smallest_right_vector={'b': 1.}, correlations=None,
                  training_ring_RMS_mm=np.sqrt(2*np.mean(r*r)), accepted=False)
    if np.linalg.norm(jac) > 0:
        _, s, vt, scales, info = joint.scaled_svd(jac)
        gamma = np.max(abs((jac/scales).T @ r[0]))/max(1., s[0]*np.linalg.norm(r))
        record.update(rank=info['rank'], condition=info['condition_number'], gamma=gamma,
                      singular_values=s, smallest_right_vector={'b': vt[-1, 0]}, correlations=[[1.]],
                      accepted=bool(code[0] == 0 and gamma <= GRAD and np.min(d) >= POLE))
    return record


def mean_gain(predict):
    zero = np.zeros((1, 2))
    jac = complex_jac(lambda w: predict(w)[0].reshape(-1, 16), zero)
    return jac.reshape(8, 2, 2).mean(axis=0).diagonal()


def inverse(predict, x, reference, gain, limit=INVERSE_LIMIT):
    def evaluate(w, ids):
        ring, d = predict(w)
        return (ring-x[ids]).reshape(len(ids), 16), d

    initial = (x.mean(axis=1)-reference.mean(axis=0))/gain
    guess, codes, steps, rms = solve(evaluate, initial, limit)
    guess[codes != 0] = np.nan
    return guess, codes, steps, 1000*rms


def homography(nodes, params):
    uv1 = np.column_stack((nodes, np.ones(len(nodes))))
    numerator = uv1 @ params[:, :6].reshape(-1, 2, 3).swapaxes(-1, -2)
    d = 1 + params[:, 6:] @ nodes.T
    return numerator/d[..., None], d


def r4(nodes, placement, c, x, frame):
    matrix, _, _ = joint.homography_fit(nodes, frame)
    initial = matrix.reshape(-1, 9)[:, :8].copy()

    def evaluate(params, ids):
        z, d = homography(nodes, params)
        return (sensor(z, placement, c, CAM)-x[ids]).reshape(len(ids), 16), d

    require(np.isfinite(evaluate(initial, np.arange(len(x)))[0]).all(), 'Nonfinite R4 seed')
    p, _, iterations, _ = solve(evaluate, initial, R4_LIMIT, refine=True)
    r, _ = evaluate(p, np.arange(len(x)))
    return -r.reshape(x.shape), iterations

def floor(r4_error, rung_error):
    if rung_error is None:
        return r4_error, np.zeros(len(r4_error), bool)
    from_rung = np.sum(rung_error**2, axis=(1, 2)) < np.sum(r4_error**2, axis=(1, 2))
    return np.where(from_rung[:, None, None], rung_error, r4_error), from_rung

def mode_basis(reference, directions, rho):
    p = reference/rho
    x, y = p.T
    zero, one = np.zeros(len(p)), np.ones(len(p))
    radius2 = x*x+y*y
    return np.column_stack([column.ravel() for column in (
        np.stack((one, zero), -1), np.stack((zero, one), -1), p, p*[1, -1], p[:, ::-1],
        p[:, ::-1]*[-1, 1], x[:, None]*p, y[:, None]*p, p*(np.sum(directions**2, axis=1)-1)[:, None],
        np.stack((radius2, zero), -1), np.stack((zero, radius2), -1))])

def decompose(residual, basis):
    flat = residual.reshape(-1, 16)
    coef = flat @ np.linalg.pinv(basis).T
    return coef, (flat - coef @ basis.T).reshape(residual.shape)

def rms(values, axis=None):
    return np.sqrt(np.mean(values**2, axis=axis))

def mode_table(error, basis, hold):
    coef, rest = decompose(1000*error, basis)
    grid = coef.reshape(101, 101, -1)
    parts = {}
    for label, mirrored in (('ux', grid[:, ::-1]), ('uy', grid[::-1])):
        partner = mirrored.reshape(coef.shape)
        parts[label+'_even_RMS_um'] = rms(((coef+partner)/2)[hold], axis=0)
        parts[label+'_odd_RMS_um'] = rms(((coef-partner)/2)[hold], axis=0)
    table = dict(RMS_um=rms(coef[hold], axis=0), MAX_um=np.max(abs(coef[hold]), axis=0),
                 diagnostic_um=coef[DIAG_IDS].T, **parts)
    points = np.linalg.norm(rest[hold], axis=2)
    return dict(modes={name: {key: values[j] for key, values in table.items()}
                       for j, name in enumerate(MODE_NAMES)}, remainder_RMS_um=rms(points),
                remainder_MAX_um=np.max(points))

def ring_scores(residual, pools):
    error = np.linalg.norm(residual, axis=-1)
    return {name: dict(states=int(mask.sum()), RMS=rms(error[mask]), MAX=np.max(error[mask]),
                       P95_state_MAX=np.percentile(error[mask].max(axis=1), 95))
            for name, mask in pools.items() if name != 'all_states'}

def gaze_scores(estimate, codes, truth, pools):
    error = np.where(codes == 0, 60*np.linalg.norm(estimate-truth, axis=-1), np.inf)
    table = {}
    for name, mask in pools.items():
        ids = np.flatnonzero(mask)
        values = error[ids]
        j = ids[np.argmax(values)]
        # Interpolate the finite order statistics only when both endpoints are finite.
        slot, ordered = .95*(len(ids)-1), np.sort(values)
        lo, hi = int(slot), int(np.ceil(slot))
        p95 = ordered[lo] + (slot-lo)*(ordered[hi]-ordered[lo]) if np.isfinite(ordered[hi]) else np.inf
        table[name] = dict(states=len(ids), counts={k: int(np.sum(codes[ids] == k)) for k in CODES},
                           valid=int(np.sum(codes[ids] == 0)), RMS=rms(values), P95=p95, MAX=error[j],
                           MAX_at=dict(state=int(j), gaze_deg=truth[j]))
    return table

def distribution(values):
    return dict(count=len(values), RMS=rms(values), P95=np.percentile(values, 95),
                MAX=np.max(values)) if len(values) else dict(count=0)

def baselines(m, w, train, scale):
    fit3, prediction, check = polynomial_fit(m, w, train, scale, 'A00 B3')
    b3 = fit3['coef']
    b2 = np.where(MASK, b3, 0.)
    matrix = design(m/scale, TERMS3)
    gain = scale/b3[LINEAR]
    return dict(coefficients_deg=dict(B1=B1, B2=b2, B3=b3), B3_check=check,
                dropped_MAX_deg=np.max(abs(b3[~MASK])), k_um_per_arcmin=np.mean(1000*abs(gain)/60),
                g_B_mm_per_deg=gain), dict(B1=matrix @ B1, B2=matrix @ b2, B3=prediction)

def gate(gates, name, ok, details=None):
    gates[name] = dict(pass_=bool(ok), details=details)
    if not ok:
        raise NumericalFailure(f'{name} failed')


def verdict(fits, results, b2, invalid=0):
    if invalid:
        return [INVALID], None, invalid
    accepted = [place for place in PLACEMENTS if fits[place]['accepted']]
    selected = min(accepted, key=lambda place: fits[place]['training_ring_RMS_mm']) if accepted else 'NONE'
    classes, lines = {}, []
    for place in PLACEMENTS:
        if place not in accepted:
            ring_class = floor_tag = gaze_class = 'UNAVAILABLE'
        else:
            rec = results[place]
            ring, bound, gaze = rec['ring_mm']['held_out'], rec['R4_floor_mm']['held_out'], rec['gaze_arcmin']['all_states']
            g1, g2 = gaze['valid'] == 10201, gaze['MAX'] < 1.
            g4 = gaze['RMS'] <= b2['RMS'] and gaze['MAX'] <= b2['MAX']
            goal = ring['MAX'] < .001
            rec.update(scientific_gates=dict(G1=g1, G2=g2, G4=g4), ring_goal_met=goal)
            ring_class = 'GOAL-MET' if goal else ('SHORT-OF-HOMOGRAPHY' if bound['MAX'] < .001 else 'HOMOGRAPHY-INSUFFICIENT')
            floor_tag = 'AT-FLOOR' if all(ring[k] <= 1.5*bound[k] for k in ('RMS', 'MAX')) else 'ABOVE-FLOOR'
            gaze_class = ('COMPETITIVE' if g4 else 'USABLE') if g1 and g2 else 'FAIL'
        classes[place] = gaze_class
        lines.append(f'TILT-A0 L0 {place}: ring={ring_class}; floor={floor_tag}; gaze={gaze_class}' + SUFFIX)
    hypothesis = 'NOT ACCEPTED' if selected == 'NONE' else ('NOT SUPPORTED' if classes[selected] == 'FAIL' else 'SUPPORTED')
    return lines + [f'TILT-A0 L0: selected={selected}; hypothesis={hypothesis}' + SUFFIX], selected, 0


def gaze_delta(a, b):
    return {pool: {key: row[key]-b[pool][key] for key in ('RMS', 'MAX')} for pool, row in a.items()}


def run(report, log):
    gates = report['validity']
    report['active_gate'] = 'V2'
    log('loading A00 and its manifest')
    entry, maps = dict(status='loading', calibration={}, timings={}), {}
    args = SimpleNamespace(quick=False, shard_index=0, input_path=accommodation_input(0))
    observed, c, H, q, inherited = load_shard(args, entry, maps, log)
    state = accommodation_states(observed, inherited, maps)
    w, groups = state['w'], state['groups']
    x = observed[:, state['node_ids']]
    del observed
    directions = NODES[state['node_ids']]
    zero, train = groups['zero'], groups['train']
    hold = np.logical_or.reduce([groups[k] for k in PARITY])
    pools = dict(train=train, held_out=hold, **{k: groups[k] for k in PARITY},
                 all_nonzero=~zero, all_states=groups['overall'], zero=zero,
                 four_corners=groups['four_corner_extremes'], **{k: groups[k] & ~zero for k in BIN_NAMES})
    gate(gates, 'V2', entry['input']['manifest_entry']['accommodation_d'] == 0 and zero[ZERO],
         dict(A_D=0, states=len(w), shard_sha256=entry['input']['sha256'],
              split_counts={k: int(pools[k].sum()) for k in ('train', *PARITY, 'zero')}))
    report['active_gate'] = 'V3'
    pre, status = joint.camera_inverse(x-c)
    closure = 1000*np.max(np.linalg.norm(joint.camera(pre)-(x-c), axis=-1))
    tangential, radial = (np.min(status[k]) for k in ('min_tangential', 'min_radial'))
    gate(gates, 'V3', closure < 1e-9 and min(tangential, radial) > 0 and status['converged'].all(),
         dict(closure_MAX_um=closure, minimum_tangential=tangential, minimum_radial=radial))
    report['active_gate'] = 'V4'
    origin, m = state['origin'], state['centered']
    scale = np.max(abs(m[train]), axis=0)
    camera_record = camera_constants()
    gate(gates, 'V4', np.linalg.norm(c) <= 1e-12 and
         np.max(abs(np.r_[H-H0, q-Q0, scale-SCALE, origin-ORIGIN])) <= 1e-12)
    report['known'] = dict(Z0_mm=x[ZERO], z0_mm=pre[ZERO], c_mm=c, camera=camera_record,
                           H0_mm=H, q0=q, origin_mm=origin, scales_mm=scale, wmax_deg=WMAX,
                           fixed_tilt_gain_deg=WMAX, kappa_per_mm=0., field_labels=-directions)
    report['active_gate'] = 'V6'
    base, estimates = baselines(m, w, train, scale)
    report['baselines'] = base
    gate(gates, 'V6', base['B3_check']['rank'] == 10 and base['dropped_MAX_deg'] <= 1e-9 and
         np.isfinite(base['g_B_mm_per_deg']).all(), base['dropped_MAX_deg'])
    scores = {key: gaze_scores(estimate, np.zeros(len(w), int), w, pools) for key, estimate in estimates.items()}
    base.update(gaze_arcmin=scores, B2_minus_B3_arcmin=gaze_delta(scores['B2'], scores['B3']))
    b1, b2 = (scores[key]['all_states'] for key in ('B1', 'B2'))
    gate(gates, 'V5', abs(b1['RMS']-.0652) <= 1e-4 and abs(b1['MAX']-.0956) <= 1e-4, b1)
    start = base['g_B_mm_per_deg'].mean()/TURN
    fits, results = report['fits'], report['placements']
    references = dict(P=pre[ZERO], S=x[ZERO]-c)
    predictions = {}
    report['active_gate'] = 'V7'
    for place, ref in references.items():
        log(f'fitting L0 {place}')
        record = fits[place] = fit(ref, place, c, w[train], x[train], start)
        predictions[place], d = forward(ref, place, c, w, record['b_mm'])
        record['D_min'] = np.min(d)
    gate(gates, 'V7', all(np.isfinite(predictions[p]).all() and np.isfinite(rec['D_min']) and
         (not rec['accepted'] or rec['D_min'] >= POLE) for p, rec in fits.items()))
    zeros = {p: 1000*np.max(np.linalg.norm(predictions[p][ZERO]-x[ZERO], axis=-1)) for p in PLACEMENTS}
    gate(gates, 'V8', max(zeros.values()) <= 1e-9 and
         all(np.all(estimates[key][ZERO] == 0.) for key in ('B1', 'B2')), zeros)
    gate(gates, 'V11', all(not record['accepted'] or record['b_mm'] < 0 for record in fits.values()))
    report['active_gate'] = 'V9'
    basis = mode_basis(pre[ZERO], directions, H0*(1+Q0))
    rank = np.linalg.matrix_rank(basis)
    gate(gates, 'V9', rank == 11, rank)
    report['active_gate'] = 'V7'
    for place, ref in references.items():
        record = fits[place]
        error = x-predictions[place] if record['accepted'] else None
        log(f'R4 upper-bound floor {place}')
        r4_error, r4_steps = r4(ref, place, c, x, pre if place == 'P' else x-c)
        bound, from_rung = floor(r4_error, error)
        rec = results[place] = dict(R4_floor_mm=ring_scores(bound, pools), R4_raw_mm=ring_scores(r4_error, pools),
            R4_steps=distribution(r4_steps), R4_modes=mode_table(r4_error, basis, hold),
            R4_floor_modes=mode_table(bound, basis, hold), floor_from_rung=int(from_rung.sum()))
        if not record['accepted']:
            rec.update(status='unavailable', ring_goal_met=None)
            continue
        log(f'inverting L0 {place}')
        def predict(angles):
            return forward(ref, place, c, angles, record['b_mm'])
        gain = mean_gain(predict)
        difference = abs(gain/base['g_B_mm_per_deg']-1)
        record.update(g_M_mm_per_deg=gain, gain_relative_difference=difference, gain_flag=np.any(difference > .01))
        estimate, codes, steps, runtime = inverse(predict, x, x[ZERO], gain)
        log(f'scoring L0 {place}')
        gaze = gaze_scores(estimate, codes, w, pools)
        rec.update(status='scored', ring_mm=ring_scores(error, pools), gaze_arcmin=gaze,
                   modes=mode_table(error, basis, hold), runtime_ring_RMS_um=distribution(runtime[codes == 0]),
                   inverse_steps=distribution(steps), outside_field=int(np.any(abs(estimate) > WMAX, axis=1).sum()),
                   gaze_minus_baseline_arcmin={k: gaze_delta(gaze, v) for k, v in scores.items()})
    return verdict(fits, results, b2)


def selftests(log, results):
    def check(name, ok):
        results.append(f'{name} {"PASS" if ok else "FAIL"}')
        log(results[-1])

    rng = np.random.default_rng(0)
    nodes = NODES[EIGHT]*H0*(1+Q0*np.sum(NODES[EIGHT]**2, axis=1, keepdims=True))
    c, b, w = np.zeros(2), -31.5, np.array([[8., -11.]])
    pre_camera = (nodes, 'P', c)
    tangent = np.array([np.tan(w[0, 0]*TURN)/np.cos(w[0, 1]*TURN), np.tan(w[0, 1]*TURN)])
    identity = transform(nodes, w*0, b, -.02)[0]
    centre = transform(c[None], w, b, 1/b)[0]
    mirror = transform(nodes, -w, -b, .02)[0]
    close = lambda a, v, tol: np.max(abs(a-v)) <= tol
    cam_truth = joint.camera(nodes)
    params = np.array([[b, -.02, *w[0]]])
    def mapped(p):
        return forward(*pre_camera, p[:, 2:], p[:, 0], p[:, 1])[0].reshape(-1, 16)
    jac = complex_jac(mapped, params)[0]
    fd = []
    for j, unit in enumerate(np.eye(4)):
        h = 1e-5*max(1., abs(params[0, j]))
        fd.append(((mapped(params+h*unit)-mapped(params-h*unit))/(2*h))[0])
    fd = np.array(fd).T
    check('ST1', close(identity, nodes, 1e-15) and close(centre, b*tangent, 1e-12) and
          close(mirror, transform(nodes, w, b, -.02)[0], 1e-13) and
          np.max(abs(camera(nodes)-cam_truth)) <= 1e-15*np.max(abs(cam_truth)) and
          np.all(np.linalg.norm(jac-fd, axis=0) <= 1e-6*np.linalg.norm(jac, axis=0)))
    check('ST2', np.array_equal(tilt(w*0), w*0) and L0['names'] == ('b',) and
          np.array_equal(L0['tied'] @ np.array([b])+L0['fixed'], TILT[MASK]))
    lin = np.linspace(-WMAX, WMAX, 21)
    grid = np.stack(np.meshgrid(lin, lin), axis=-1).reshape(-1, 2)
    off = np.vstack((WMAX*DIAG[-4:], rng.uniform(-WMAX, WMAX, (46, 2))))
    initial_h = np.array([1., 0, 0, 0, 1, 0, 0, 0])
    homographies_true = initial_h+rng.normal(0., .01, (8, 8))
    recovery, inverses, homographies = [], [], []
    for place in PLACEMENTS:
        ref = camera(nodes) if place == 'S' else nodes
        def predict(angles):
            return forward(ref, place, c, angles, b)
        result = fit(ref, place, c, grid, predict(grid)[0], -30.)
        measured, reference, gain = predict(off)[0], predict(w*0)[0][0], mean_gain(predict)
        recovery.append(result['accepted'] and result['b_mm'] < 0 and close(reference, camera(nodes), 1e-12)
                        and abs(result['b_mm']/b-1) <= 1e-8 and result['Phi_mm2'] <= 1e-20)
        estimate, codes, _, _ = inverse(predict, measured, reference, gain)
        invalid = measured[:1].copy()
        invalid[0, 0, 0] = np.nan
        def pole(angles):
            ring, d = predict(angles)
            return ring, .05*d
        failed = gaze_scores(off[:2], np.array([0, 1]), off[:2], {'pool': np.ones(2, bool)})['pool']
        inverses.append(np.all(codes == 0) and 60*np.max(np.linalg.norm(estimate-off, axis=1)) <= 1e-8 and
            inverse(predict, invalid, reference, gain)[1][0] == 1 and inverse(pole, measured[:1], reference, gain)[1][0] == 7
            and inverse(predict, measured[:1], reference, gain, limit=1)[1][0] == 6 and
            np.isinf(failed['RMS']) and np.isinf(failed['MAX']))
        targets = sensor(homography(ref, homographies_true)[0], place, c, CAM)
        undistorted = joint.camera_inverse(targets)[0] if place == 'P' else targets
        error, _ = r4(ref, place, c, targets, undistorted)
        homographies.append(np.max(np.linalg.norm(error, axis=-1)) <= 1e-10)
    check('ST3', all(recovery))
    check('ST4', all(inverses))
    a, d = (np.broadcast_to(np.array(v)[:, None, None], (2, 8, 2)) for v in ([1., 2.], [2., 1.]))
    bound, from_rung = floor(a, d)
    check('ST5', all(homographies) and np.array_equal(from_rung, [False, True]) and np.all(bound == 1.))
    basis = mode_basis(nodes, NODES[EIGHT], H0*(1+Q0))
    modes = rng.normal(0., .01, (2, 11))
    coef, remainder = decompose((modes @ basis.T).reshape(2, 8, 2), basis)
    check('ST6', np.linalg.matrix_rank(basis) == 11 and close(coef, modes, 1e-12) and close(remainder, 0., 1e-12))
    record, _ = baselines(grid*SCALE/WMAX, design(grid/WMAX, TERMS3) @ B1, np.ones(len(grid), bool), SCALE)
    expect = np.zeros((10, 2))
    expect[[1, 6, 8], 0] = [-12.6161413922, .00971792148118, .109410571639]
    expect[[2, 7, 9], 1] = [-12.5083151466, -.194976150448, .00969049517256]
    check('ST7', np.array_equal(B1, expect) and all(close(v, expect, 1e-12) for v in record['coefficients_deg'].values())
          and close(record['k_um_per_arcmin'], np.mean(1000*SCALE/(60*abs(expect[LINEAR]))), 1e-12))
    check('ST8', close(forward(*pre_camera, w, b, coeff=(0., 0.))[0], forward(nodes, 'S', c, w, b)[0], 1e-15))
    check('ST9', test_verdict())
    require(all(line.endswith(' PASS') for line in results), 'Synthetic check failed')


def test_verdict():
    def trial(ring, bound, gaze=.5, valid=10201, available=(True, True)):
        fits = {p: dict(accepted=ok, training_ring_RMS_mm=1.) for p, ok in zip(PLACEMENTS, available)}
        results = {p: dict(ring_mm={'held_out': dict(RMS=ring, MAX=ring)},
                           R4_floor_mm={'held_out': dict(RMS=bound, MAX=bound)},
                           gaze_arcmin={'all_states': dict(valid=valid, MAX=gaze, RMS=gaze)}) for p in PLACEMENTS}
        return verdict(fits, results, dict(MAX=.5, RMS=.5))

    tie, p, _ = trial(.001, .0009)
    high, _, _ = trial(.003, .001, gaze=.6)
    one, s, _ = trial(.0009, .0009, available=(False, True))
    none, selected, code = trial(.001, .001, available=(False, False))
    invalid, _, bad_code = verdict({}, {}, {}, invalid=3)
    try:
        with redirect_stderr(io.StringIO()):
            options(['--rung', 'L1'])
    except SystemExit as exc:
        cli_code = exc.code
    else:
        cli_code = None
    return (p == 'P' and 'SHORT-OF-HOMOGRAPHY; floor=AT-FLOOR; gaze=COMPETITIVE' in tie[0] and
            'hypothesis=SUPPORTED' in tie[-1] and 'hypothesis=SUPPORTED' in high[-1] and
            'HOMOGRAPHY-INSUFFICIENT; floor=ABOVE-FLOOR; gaze=USABLE' in high[0] and
            'NOT SUPPORTED' in trial(.0009, .0009, gaze=1.)[0][-1] and
            'NOT SUPPORTED' in trial(.0009, .0009, valid=10200)[0][-1] and
            s == 'S' and 'ring=UNAVAILABLE; floor=UNAVAILABLE; gaze=UNAVAILABLE' in one[0] and
            'ring=GOAL-MET' in one[1] and selected == 'NONE' and 'hypothesis=NOT ACCEPTED' in none[-1] and
            code == 0 and invalid == [INVALID] and bad_code == 3 and cli_code == 2 and
            all(line.endswith(SUFFIX) for line in tie+high+one+none+invalid) and len(set(FILES['L0']+FILES['selftest'])) == 5)

def main(argv=None):
    args = options(argv)
    summary, progress, *constants = FILES[args.rung or 'selftest']
    def write(name, value, mode='w'):
        guard()
        with (OUT/name).open(mode, encoding='utf-8') as stream:
            stream.write(value + '\n')
    last_progress = monotonic()
    def log(message, heartbeat=False, *, mode='a'):
        nonlocal last_progress
        if not heartbeat or monotonic() - last_progress >= 60:
            write(progress, datetime.now(timezone.utc).isoformat(timespec='seconds') + ' ' + message, mode)
            last_progress = monotonic()
    try:
        guard()
        OUT.mkdir(parents=True, exist_ok=True)
        log('selftest start; synthetic only; no trace input', mode='w')
    except (OSError, RuntimeError, ValueError):
        print(INVALID if args.rung else 'SELFTEST FAIL')
        return 3 if args.rung else 4
    report = dict(rung='L0', label=LABEL, validity={}, fits={}, placements={}, selftest=[], active_gate='V1')
    lines, selected, code = verdict({}, {}, {}, invalid=4)
    try:
        selftests(log, report['selftest'])
        gate(report['validity'], 'V1', True)
        log('selftest PASS')
        lines, selected, code = run(report, log) if args.rung else ([], None, 0)
    except Exception as exc:
        active = report['active_gate']
        if all(item['pass_'] for item in report['validity'].values()):
            report['validity'][active] = dict(pass_=False, details=f'{type(exc).__name__}: {exc}')
        lines, selected, code = verdict({}, {}, {}, invalid={'V1': 4, 'V2': 2}.get(active, 3))
        log(f'{active} {type(exc).__name__}: {exc}')
    report.pop('active_gate')
    try:
        if args.rung:
            report.update(status='invalid' if code else 'completed', exit_code=code, selected=selected, verdict=lines,
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                settings=dict(limits=[FIT_LIMIT, INVERSE_LIMIT, R4_LIMIT], damping=DAMPING, rejections=REJECTIONS,
                              gradient_limit=GRAD, condition_limit=joint.COND, D_min=POLE, ring_goal_um=1.),
                counts=dict(fitted=dict(L0=1, B1_used=6, B2=6, B3=20, R4_per_state=8),
                            known=dict(reference=16, camera_P=5, camera_S=0, baseline_normalization=4, wmax=1)),
                tilt_tensor_deg=TILT, terms=TERMS3, tilt_table_deg=dict(w=WMAX*DIAG, tilt=tilt(WMAX*DIAG), delta=0.*DIAG))
            write(constants[0], encode(report, indent=2))
            rows = [LABEL, 'L0 [Derived: settings and geometry. Empirical: scores and gates.]']
            for key, value in report.items():
                if key not in ('label', 'verdict', 'placements'):
                    rows.append(f'{key}\n{encode(value, indent=2)}')
            for place, result in report['placements'].items():
                k = report['baselines']['k_um_per_arcmin']
                rows.append(place)
                for key, value in result.items():
                    if key.endswith('_mm'):
                        for pool, metrics in value.items():
                            um = {field: value*1000 for field, value in metrics.items() if field != 'states'}
                            rows.append(f'{key[:-3]} {pool} n={metrics["states"]} um={encode(um)} arcmin-equivalent='
                                        + encode({field: value/k for field, value in um.items()}))
                    else:
                        rows.append(f'{key}\n{encode(value, indent=2)}')
            write(summary, '\n'.join(rows + lines))
        else:
            lines = ['SELFTEST FAIL' if code else 'SELFTEST PASS']
            write(summary, '\n'.join(report['selftest'] + lines))
        log(f'terminal exit_code={code}')
    except (OSError, RuntimeError, ValueError):
        lines, code = ([INVALID], 3) if args.rung else (['SELFTEST FAIL'], 4)
    print('\n'.join(lines))
    return code


if __name__ == '__main__':
    sys.exit(main())
