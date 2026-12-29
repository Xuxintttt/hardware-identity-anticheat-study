"""Independent check of the four original synthetic decision tables (Python 3.10+).

Within this script's directory:
    python independent.py
    python independent.py ../data --debug

The only optional path is the directory containing the four CSVs. The grid,
costs and error tolerances are fixed to this paper. Missing/duplicate cases,
invalid numbers and incorrect NA markers are errors. Exit codes: 0 pass,
1 verification error, 2 CLI usage error. No file writes or network access.

No import of study.py. Integrate out U algebraically. For each behavioral
tier, partition the eight possible observation patterns and minimize
*unnormalized* expected loss. Decimal (38 significant digits) is used for
mass, cost and policy comparisons. Brier/log scores and the final tolerance
test use binary64. All numbers refer to fictional candidate pairs.
"""
from __future__ import annotations

import argparse
import csv
from decimal import Decimal as D, DecimalException, getcontext
from functools import lru_cache
from itertools import product
from math import isclose, isfinite, log2
from pathlib import Path
import sys

getcontext().prec = 38
ZERO = D(0)
N = 100_000
NAMES = ('shared', 'copy', 'scale', 'y0', 'c_fp', 'quality')
BASE = tuple(map(D, ('.2', '.95', '1', '.001', '400', '1')))
DENOM = D('.0079615')
POS_TIERS = tuple(map(D, ('.07', '.33', '.60')))
NEG_TIERS = tuple(map(D, ('.95', '.048', '.002')))
PRICE = tuple(map(D, ('.015', '.04', '.015')))
MASKS = (1, 2, 4)
PATTERNS = tuple(range(8))
FIXED = {'event': 0, 'A': 1, 'B': 2, 'C': 4, 'AB': 3, 'AC': 5, 'BC': 6, 'ABC': 7}
MODES = (*FIXED, 'indep', 'sequential', 'perfect_D', 'D_only')
RTOL = 5.01e-12     # Published CSVs have 12 significant digits.
ATOL = 2e-14


@lru_cache(None)
def joint(params):
    """Rows contain (g, d, tier, pattern, negative mass, positive mass)."""
    shared, rho, _, y0, _, quality = params
    records = []
    for g, d in product((0, 1), repeat=2):
        wt = (shared if g else 1 - shared) * (D('.06') if d else D('.94'))
        u = (D('.1') if g else D('.9')) if d else D('.015')
        actual = u * D('.12') + (1 - u) * y0
        pa = D('.5') + quality * (D('.35') if d else D('-.40'))
        pb = D('.5') + quality * (D('.28') if d else D('-.32'))
        for x in PATTERNS:
            a, b, c = (bool(x & mask) for mask in MASKS)
            # Duplicate and independent branches of the symmetric (A,C) mixture.
            copied_or_fresh = (rho if a == c else ZERO) + (1 - rho) * (pa if c else 1-pa)
            obs = (pa if a else 1-pa) * copied_or_fresh * (pb if b else 1-pb)
            for z in range(3):
                negative = wt * obs * (1 - actual) * NEG_TIERS[z]
                positive = wt * obs * actual * POS_TIERS[z]
                records.append((g, d, z, x, negative, positive))
    if abs(sum(n + y for _, _, _, _, n, y in records) - 1) >= D('1e-28'):
        raise ValueError("unexpected probability mass")
    return records


@lru_cache(None)
def oracle(params):
    """A state is a set of still possible patterns, not an observation vector."""
    dist = joint(params)
    scale = params[2]
    false_cost = D('.015') * params[4]

    def stop(n, y):
        no_review = y * 100
        review = y * 11 + n * (false_cost + 1)  # k=1, (1-s)*C_FN=10
        return min(no_review, review), review < no_review, float(y / (n + y)) if n + y else 0.

    def pool(predicate):
        selected = [item for item in dist if predicate(item)]
        return sum(item[4] for item in selected), sum(item[5] for item in selected)

    @lru_cache(None)
    def leaf(z, indices):
        n, y = pool(lambda e: e[2] == z and e[3] in indices)
        cost, action, estimate = stop(n, y)
        return n + y, cost, action, estimate

    @lru_cache(None)
    def tree(z, indices):
        mass, best, act, estimate = leaf(z, indices)
        assignments = {x: (0, act, estimate) for x in indices}
        for i, mask in enumerate(MASKS):
            minus = tuple(x for x in indices if not (x & mask))
            plus = tuple(x for x in indices if x & mask)
            if not minus or not plus:
                continue
            v0, d0 = tree(z, minus)
            v1, d1 = tree(z, plus)
            value = v0 + v1 + mass * scale * PRICE[i]
            # Exact ties favor stopping, then the first partition in A,B,C order.
            if value < best - D('1e-30'):
                best = value
                assignments = {x: (used | mask, action, p)
                               for x, (used, action, p) in (d0 | d1).items()}
        return best, assignments

    @lru_cache(None)
    def choose(mode, d, z, x):
        if mode == 'sequential':
            return tree(z, PATTERNS)[1][x]
        if mode in ('perfect_D', 'D_only'):
            n, y = pool(lambda e: e[1] == d and (e[2] == z or mode == 'D_only'))
            return 0, *stop(n, y)[1:]
        used = FIXED['ABC'] if mode == 'indep' else FIXED[mode]
        indices = tuple(j for j in PATTERNS if (j & used) == (x & used))
        return used, *leaf(z, indices)[2:]

    return choose, tree


def metrics(truth, design, mode):
    if mode == 'indep':
        design = design[:1] + (ZERO,) + design[2:]
    policy, _ = oracle(design)
    negatives, wrong = [ZERO, ZERO], [ZERO, ZERO]
    prior = tp = fp = reviews = cost = times = buy = payload = tests = ZERO
    brier = bits = 0.
    for g, d, z, x, n, y in joint(truth):
        if not n + y:
            continue
        selected, act, p = policy(mode, d, z, x)
        negatives[g] += n
        prior += y
        if act:
            tp += y * D('.90')
            fp += n * D('.015')
            wrong[g] += n * D('.015')
            reviews += n + y
        if selected:
            buy += n + y
        for i, h in enumerate(MASKS):
            if selected & h:
                payload += (n + y) * (32 if i == 1 else 16)
                times += (n + y) * (100 if i == 1 else 30)
                cost += (n + y) * truth[2] * PRICE[i]
                tests += n + y
        brier += float(n) * p**2 + float(y) * (1-p)**2
        bits -= float(n) * log2(1-p) + float(y) * log2(p)
    gross = reviews + fp * truth[4] + (prior - tp) * 100
    return {
        'prior_y': prior, 'review': N*reviews, 'true_action': N*tp,
        'false_action': N*fp, 'missed': N*(prior-tp),
        'precision': tp/(tp+fp) if tp+fp else None, 'recall': tp/prior,
        'fpr': fp/(1-prior), 'fpr_private_per100k': N*wrong[0]/negatives[0],
        'fpr_shared_per100k': N*wrong[1]/negatives[1], 'any_observation': buy,
        'observations': tests, 'payload_bytes': payload, 'service_us': times,
        'bits': bits, 'brier': brier, 'acquisition_loss': N*cost,
        'decision_loss': N*gross, 'total_loss': N*(gross+cost)
    }


def grid():
    """Keys are defined outside the files so omitted rows cannot pass silently."""
    def costs(params, index, value):
        return params[:index] + (value,) + params[index + 1:]

    prices = '50 100 200 400 800 1600 3200'
    sensitivity = {}
    for i, levels in enumerate((
        '.01 .1 .2 .4 .6 .8 .95', '0 .5 .8 .9 .95 .99 1',
        '0 .05 .1 .25 .5 1 2 5 10 20', '.0001 .0005 .001 .002 .005 .01 .02',
        prices, '0 .25 .5 .75 .9 1'
    )):
        for value in map(D, levels.split()):
            truth = costs(BASE, i, value)
            key = NAMES[i], value
            for mode in MODES:
                sensitivity[key + ('updated', mode)] = (truth, truth)
            if NAMES[i] in ('shared', 'quality', 'y0', 'copy'):
                for mode in ('event', 'ABC', 'sequential'):
                    sensitivity[key + ('frozen', mode)] = (truth, BASE)
    fixed = {}
    for shared in map(D, '.05 .1 .2 .4 .6 .8 .95'.split()):
        u = D('.06') * (D('.9') - D('.8') * shared) + D('.94') * D('.015')
        y0 = (DENOM - u * D('.12')) / (1 - u)
        if not ZERO < y0 < D('.12'):
            raise ValueError('infeasible fixed prevalence')
        truth = costs(costs(BASE, 0, shared), 3, y0)
        for mode in ('event', 'ABC', 'sequential', 'perfect_D'):
            fixed[shared, 'updated', mode] = truth, truth
            fixed[shared, 'frozen', mode] = truth, BASE
    common = {(price, mode): (BASE, costs(BASE, 4, price))
              for price in map(D, prices.split()) for mode in (*FIXED, 'sequential')}
    return {
        'base': (('mode',), {(m,): (BASE, BASE) for m in MODES}),
        'sensitivity': (('parameter', 'value', 'design', 'mode'), sensitivity),
        'common_cost': (('design_fp', 'mode'), common),
        'fixed_prevalence': (('shared', 'design', 'mode'), fixed)
    }


def check(folder, debug):
    total = numeric = na = 0
    largest_abs = largest_rel = 0.
    fields = set(metrics(BASE, BASE, 'event'))
    for table, (keys, expected) in grid().items():
        name = folder / (table + '.csv')
        seen, count, missing = set(), 0, 0
        with name.open(encoding='utf-8-sig', newline='') as fp:
            reader = csv.DictReader(fp)
            columns = fields | set(keys)
            if table == 'fixed_prevalence':
                columns.add('y0')
            if set(reader.fieldnames or []) != columns or len(reader.fieldnames) != len(columns):
                raise ValueError(f'{table}: missing, duplicate or unexpected columns')
            for row in reader:
                where = f'{table}:{reader.line_num}'
                if None in row or any(not value for value in row.values()):
                    raise ValueError(f'{where}: incomplete or malformed row')
                key = tuple(D(row[k]) if k in ('value', 'shared', 'design_fp') else row[k] for k in keys)
                if key not in expected or key in seen:
                    raise ValueError(f'{where}: duplicated or unexpected case {key}')
                seen.add(key)
                truth, design = expected[key]
                if table == 'fixed_prevalence' and not isclose(
                        float(row['y0']), float(truth[3]), rel_tol=RTOL, abs_tol=ATOL):
                    raise ValueError(f'{where}: invalid fixed-prevalence y0')
                computed = metrics(truth, design, row['mode'])
                for field, value in computed.items():
                    actual = row[field]
                    if value is None:
                        if actual != 'NA':
                            raise ValueError(f'{where}: {field} has empty denominator, expected NA')
                        missing += 1
                        continue
                    reference, observed = float(value), float(actual)
                    if not isfinite(observed) or not isclose(
                            observed, reference, rel_tol=RTOL, abs_tol=ATOL):
                        raise ValueError(f'{where}: {field} expected {reference:.15g}, found {actual}')
                    err = abs(observed - reference)
                    largest_abs = max(largest_abs, err)
                    if reference:
                        largest_rel = max(largest_rel, err / abs(reference))
                    count += 1
        if len(seen) != len(expected):
            raise ValueError(f'{table}: omitted {len(expected)-len(seen)} expected cases')
        print(f'{table}: {len(seen)} rows, {count} numeric, {missing} NA')
        total += len(seen)
        numeric += count
        na += missing
    print(f'PASS: {total} rows; {numeric} numeric + {na} NA. '
          f'Max abs. residual {largest_abs:.4g}, max rel. residual {largest_rel:.4g}.')
    if debug:
        explain_tiers()


def explain_tiers():
    """Derive a tier-conditioned comparator, without reading a fifth CSV."""
    policy, tree = oracle(BASE)
    all_fixed = all_dynamic = ZERO
    for z in range(3):
        values = {}
        for mode in FIXED:
            cost = ZERO
            for _, d, tier, x, n, y in joint(BASE):
                if tier != z:
                    continue
                mask, action, _ = policy(mode, d, z, x)
                cost += (11*y + 7*n) if action else 100*y
                cost += (n+y)*sum(price for bit, price in zip(MASKS, PRICE) if mask & bit)
            values[mode] = N*cost
        best = min(values.values())
        tied = ','.join(mode for mode in FIXED if values[mode] == best)
        dp = N * tree(z, PATTERNS)[0]
        all_fixed += best
        all_dynamic += dp
        print(f'Z={z}: fixed-by-tier {tied} {best:.10f}; dynamic {dp:.10f}')
    print(f'Per 100k: fixed-by-tier {all_fixed:.10f}; dynamic {all_dynamic:.10f}; '
          f'gap {all_fixed - all_dynamic:.10f}')


def main():
    parser = argparse.ArgumentParser(description='Check the four original synthetic CSV tables.')
    parser.add_argument('directory', nargs='?', type=Path,
                        default=Path(__file__).resolve().parents[1] / 'data',
                        help='directory of study CSVs (default: ../data relative to this script)')
    parser.add_argument('--debug', action='store_true',
                        help='also show separate contributions to the cost of the base policies')
    args = parser.parse_args()
    try:
        check(args.directory, args.debug)
    except (OSError, csv.Error, ValueError, DecimalException) as err:
        print(f'FAIL: {err}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
