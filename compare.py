"""Did the change make the answers better or worse? Plain Python, nothing to install."""
import random

def compare(old, new, group=None, times=10000):
    """old, new: question -> share of tries that were right, 0 to 1.
    group: question -> group name. Give reworded copies the same name."""
    sums = {}
    for q in old:
        s = sums.setdefault(group[q] if group else q, [0, 0])
        s[0] += new[q] - old[q]
        s[1] += 1
    groups, n, rng = list(sums.values()), len(old), random.Random(1)
    change = sum(d for d, _ in groups) / n
    draws, as_big = [], 0
    for _ in range(times):
        pick = rng.choices(groups, k=len(groups))               # draw the questions again
        draws.append(sum(d for d, _ in pick) / sum(k for _, k in pick))
        coin = sum(d if rng.random() < .5 else -d for d, _ in groups)  # flip each sign
        as_big += abs(coin) / n >= abs(change) - 1e-12
    draws.sort()
    low, high = draws[int(.025 * times)], draws[int(.975 * times) - 1]
    return dict(
        fixed=sum(new[q] > old[q] for q in old), broke=sum(new[q] < old[q] for q in old),
        change=change, low=low, high=high, luck=(as_big + 1) / (times + 1),
        verdict="better" if low > 0 else "worse" if high < 0 else
                "same, within 5 points" if low > -.05 and high < .05 else "can't tell")

if __name__ == "__main__":
    # Made-up numbers: 100 questions, 60 right before. The change fixes 12 and breaks 4.
    old = {i: float(i < 60) for i in range(100)}
    new = {**old, **{i: 1.0 for i in range(60, 72)}, **{i: 0.0 for i in range(4)}}
    print(compare(old, new))
