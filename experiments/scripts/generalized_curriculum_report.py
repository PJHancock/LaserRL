"""Summarize generalized curriculum performance and locate the largest drop."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import statistics


def read_csv(path):
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))


def report(root):
    root = Path(root)
    summary = read_csv(root / 'summary.csv')
    progress = read_csv(root / 'progress.csv')
    conditions = list(dict.fromkeys(row['condition'] for row in summary))
    lines = ['# Generalized two-mirror experiment', '',
             '## Held-out randomized-layout, random-start test', '',
             '| Condition | Solves | Rate | Mean invalid actions |',
             '| --- | ---: | ---: | ---: |']
    for condition in conditions:
        rows = [row for row in summary if row['condition'] == condition]
        episodes = sum(int(row['episodes']) for row in rows)
        successes = sum(round(float(row['solve_rate']) * int(row['episodes'])) for row in rows)
        invalid = statistics.mean(float(row['mean_invalid_actions']) for row in rows)
        lines.append(f'| {condition} | {successes}/{episodes} | {successes/episodes:.1%} | {invalid:.1f} |')

    available = {row['evaluation_level'] for row in progress}
    random_level = ('randomized_random_validation' if 'randomized_random_validation' in available
                    else 'randomized_random')
    levels = ['fixed_near', 'randomized_near', random_level]
    headers = ['fixed_near', 'randomized_near',
               'randomized_random_validation' if random_level.endswith('validation')
               else 'randomized_random_checkpoint', 'test_randomized_random']
    lines += ['', '## Latest validation checkpoint and final test', '',
              '| Condition | ' + ' | '.join(headers) + ' |',
              '| --- | ' + ' | '.join('---:' for _ in headers) + ' |']
    final_rates = {}
    for condition in conditions:
        rates = []
        for level in levels:
            rows = [row for row in progress if row['condition'] == condition
                    and row['evaluation_level'] == level]
            max_step = max(int(row['steps']) for row in rows)
            rows = [row for row in rows if int(row['steps']) == max_step]
            rate = statistics.mean(float(row['solve_rate']) for row in rows)
            rates.append(rate)
        test_rate = statistics.mean(float(row['solve_rate']) for row in summary if row['condition'] == condition)
        final_rates[condition] = rates
        lines.append('| ' + condition + ' | ' + ' | '.join(f'{rate:.1%}' for rate in rates + [test_rate]) + ' |')

    drops = []
    for condition, rates in final_rates.items():
        for index, (before, after) in enumerate(zip(rates, rates[1:])):
            drops.append((before - after, condition, levels[index], levels[index + 1]))
    lines += ['', '## Largest observed difficulty drop', '']
    if drops:
        amount, condition, before, after = max(drops)
        if amount <= 0:
            lines.append('No validation solve-rate drop was observed. The levels stayed at the performance floor or improved.')
        else:
            lines.append(f'The largest mean validation drop was **{amount:.1%}** for `{condition}`, from `{before}` to `{after}`.')
    else:
        lines.append('Not enough levels were present to calculate a drop.')

    if any(row['evaluation_level'] == 'randomized_random' for row in progress):
        lines += ['', '## Evaluation note', '',
                  'This run used the final randomized test bank in checkpoint progress measurements. No checkpoint was selected from those scores, but the test bank was repeatedly observed. The experiment script now creates a separate randomized random-start validation bank for checkpoint tracking and reserves the test bank for the final summary.']
    lines += ['', 'Progression detail is in `progress.csv`; per-episode final test results are in each condition/seed `test.csv`.']
    destination = root / 'report.md'
    destination.write_text('\n'.join(lines) + '\n')
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', default='experiments/runs-generalized-curriculum-v1')
    args = parser.parse_args()
    print(report(args.runs))


if __name__ == '__main__':
    main()
