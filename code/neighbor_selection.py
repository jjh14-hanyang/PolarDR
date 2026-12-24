"""Selection of signed interaction histories for experimental aggregation."""


def select_balanced_neighbors(history, budget):
    """Select recent signed neighbors within a positive budget.

    Each polarity initially receives floor(budget / 2) slots. Unused slots,
    including the odd slot, are filled by recency across both polarities.
    The returned interactions retain their original chronological order.
    """
    if budget <= 0:
        raise ValueError('Balanced neighbor budget must be positive')
    positive = [i for i, edge in enumerate(history) if edge[3] == 1]
    negative = [i for i, edge in enumerate(history) if edge[3] != 1]
    quota = budget // 2
    selected = set(positive[-quota:] if quota else [])
    selected.update(negative[-quota:] if quota else [])
    for i in range(len(history) - 1, -1, -1):
        if len(selected) >= budget:
            break
        selected.add(i)
    return [history[i] for i in sorted(selected)]
