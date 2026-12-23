"""Association Rule Mining: Pure-Python Apriori AND FP-Growth comparison."""
from __future__ import annotations

import time
from collections import Counter, defaultdict
from itertools import combinations
from typing import Any

import pandas as pd

from .config import RULES_APRIORI_PATH, RULES_FPGROWTH_PATH


def build_baskets(
    df: pd.DataFrame, country: str | None = "United Kingdom", top_items: int = 80
) -> tuple[list[set[str]], dict[str, Any]]:
    """Build market-basket itemsets (InvoiceNo -> set of Descriptions)."""
    sub = df if country is None else df[df["Country"] == country]
    # Keep top_items most frequent SKUs for tractable, clean interpretable rule mining
    top_desc = sub["Description"].value_counts().head(top_items).index
    sub = sub[sub["Description"].isin(top_desc)]

    grouped = sub.groupby("InvoiceNo")["Description"].apply(lambda s: set(s.tolist()))
    # Keep multi-item baskets (or all baskets for accurate support)
    baskets = [b for b in grouped.tolist() if len(b) >= 1]
    meta = {
        "country_scope": country or "All Countries",
        "top_items_pool": int(len(top_desc)),
        "num_transactions": int(len(baskets)),
        "multi_item_baskets": int(sum(1 for b in baskets if len(b) >= 2)),
        "avg_basket_size": round(float(sum(len(b) for b in baskets) / max(len(baskets), 1)), 2),
    }
    return baskets, meta


def _apriori(
    baskets: list[set[str]], min_support: float = 0.02, max_len: int = 3
) -> dict[frozenset[str], float]:
    """Optimized Apriori algorithm using integer transaction bitmasks."""
    n = len(baskets)
    min_count = max(1, int(np.ceil(min_support * n))) if "np" in globals() else max(1, int(-(-min_support * n // 1)))

    # Build inverted bitmask per item
    item_mask: dict[str, int] = defaultdict(int)
    for idx, basket in enumerate(baskets):
        bit = 1 << idx
        for item in basket:
            item_mask[item] |= bit

    freq_counts: dict[frozenset[str], tuple[int, int]] = {}
    L_prev: list[tuple[frozenset[str], int]] = []
    for item, mask in item_mask.items():
        cnt = mask.bit_count()
        if cnt >= min_count:
            fs = frozenset([item])
            freq_counts[fs] = (cnt, mask)
            L_prev.append((fs, mask))

    L_prev.sort(key=lambda x: tuple(sorted(x[0])))
    k = 2
    while L_prev and k <= max_len:
        curr_map: dict[frozenset[str], int] = {}
        prev_sets = [x[0] for x in L_prev]
        prev_set_lookup = set(prev_sets)
        m = len(L_prev)
        for i in range(m):
            s1, m1 = L_prev[i]
            for j in range(i + 1, m):
                s2, m2 = L_prev[j]
                union = s1 | s2
                if len(union) != k or union in curr_map:
                    continue
                # Apriori downward-closure pruning
                if k > 2 and any(
                    frozenset(sub) not in prev_set_lookup
                    for sub in combinations(union, k - 1)
                ):
                    continue
                mask_u = m1 & m2
                cnt_u = mask_u.bit_count()
                if cnt_u >= min_count:
                    curr_map[union] = mask_u

        L_prev = sorted(curr_map.items(), key=lambda x: tuple(sorted(x[0])))
        for fs, mask in L_prev:
            freq_counts[fs] = (mask.bit_count(), mask)
        k += 1

    return {fs: cnt / n for fs, (cnt, _) in freq_counts.items()}


class _FPNode:
    __slots__ = ("item", "count", "parent", "children", "link")

    def __init__(self, item: str | None, count: int, parent: "_FPNode | None"):
        self.item = item
        self.count = count
        self.parent = parent
        self.children: dict[str, _FPNode] = {}
        self.link: _FPNode | None = None


def _build_fptree(
    transactions: list[tuple[list[str], int]], min_count: int
) -> tuple[_FPNode, dict[str, tuple[int, _FPNode | None]]] | tuple[None, None]:
    counter: Counter[str] = Counter()
    for items, weight in transactions:
        for it in items:
            counter[it] += weight

    freq_items = {it: cnt for it, cnt in counter.items() if cnt >= min_count}
    if not freq_items:
        return None, None

    header: dict[str, list[Any]] = {it: [cnt, None] for it, cnt in freq_items.items()}
    root = _FPNode(None, 0, None)

    for items, weight in transactions:
        ordered = [it for it in items if it in freq_items]
        ordered.sort(key=lambda x: (-freq_items[x], x))
        node = root
        for it in ordered:
            child = node.children.get(it)
            if child is None:
                child = _FPNode(it, weight, node)
                node.children[it] = child
                # Link into header table
                if header[it][1] is None:
                    header[it][1] = child
                else:
                    cur = header[it][1]
                    while cur.link is not None:
                        cur = cur.link
                    cur.link = child
            else:
                child.count += weight
            node = child

    return root, {k: (v[0], v[1]) for k, v in header.items()}


def _mine_fptree(
    header: dict[str, tuple[int, _FPNode | None]],
    min_count: int,
    prefix: frozenset[str],
    results: dict[frozenset[str], int],
    max_len: int,
) -> None:
    items_sorted = sorted(header.items(), key=lambda kv: (kv[1][0], kv[0]))
    for item, (support_count, node) in items_sorted:
        new_freq = prefix | {item}
        if len(new_freq) > max_len:
            continue
        results[new_freq] = support_count

        if len(new_freq) == max_len:
            continue

        # Build conditional pattern base
        cond_tx: list[tuple[list[str], int]] = []
        cur = node
        while cur is not None:
            path: list[str] = []
            parent = cur.parent
            while parent is not None and parent.item is not None:
                path.append(parent.item)
                parent = parent.parent
            if path:
                cond_tx.append((path, cur.count))
            cur = cur.link

        if cond_tx:
            _, cond_header = _build_fptree(cond_tx, min_count)
            if cond_header:
                _mine_fptree(cond_header, min_count, new_freq, results, max_len)


def _fpgrowth(
    baskets: list[set[str]], min_support: float = 0.02, max_len: int = 3
) -> dict[frozenset[str], float]:
    n = len(baskets)
    min_count = max(1, int(-(-min_support * n // 1)))
    weighted_tx = [(list(b), 1) for b in baskets]
    _, header = _build_fptree(weighted_tx, min_count)
    if not header:
        return {}
    counts: dict[frozenset[str], int] = {}
    _mine_fptree(header, min_count, frozenset(), counts, max_len)
    return {fs: cnt / n for fs, cnt in counts.items()}


def _generate_rules(
    itemsets: dict[frozenset[str], float],
    min_confidence: float = 0.30,
    min_lift: float = 1.2,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for itemset, sup_ab in itemsets.items():
        if len(itemset) < 2:
            continue
        items_list = sorted(itemset)
        for r in range(1, len(items_list)):
            for ant_tuple in combinations(items_list, r):
                ant = frozenset(ant_tuple)
                cons = itemset - ant
                sup_a = itemsets.get(ant)
                sup_b = itemsets.get(cons)
                if not sup_a or not sup_b:
                    continue
                conf = sup_ab / sup_a
                lift = conf / sup_b
                if conf >= min_confidence and lift >= min_lift:
                    leverage = sup_ab - (sup_a * sup_b)
                    conviction = (
                        (1.0 - sup_b) / (1.0 - conf)
                        if conf < 1.0 - 1e-9
                        else 999.0
                    )
                    rows.append(
                        {
                            "antecedents": " + ".join(sorted(ant)),
                            "consequents": " + ".join(sorted(cons)),
                            "antecedent_len": len(ant),
                            "consequent_len": len(cons),
                            "support": round(float(sup_ab), 4),
                            "confidence": round(float(conf), 4),
                            "lift": round(float(lift), 4),
                            "leverage": round(float(leverage), 5),
                            "conviction": round(float(min(conviction, 99.99)), 4),
                        }
                    )
    if not rows:
        return pd.DataFrame(
            columns=[
                "antecedents",
                "consequents",
                "antecedent_len",
                "consequent_len",
                "support",
                "confidence",
                "lift",
                "leverage",
                "conviction",
            ]
        )
    df_rules = pd.DataFrame(rows).sort_values(
        ["lift", "confidence", "support"], ascending=False
    ).reset_index(drop=True)
    return df_rules


def run_association_rules(
    df: pd.DataFrame,
    min_support: float = 0.02,
    min_confidence: float = 0.30,
    min_lift: float = 1.2,
    max_len: int = 3,
    top_items: int = 80,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run both Apriori and FP-Growth on real UK market baskets and compare performance."""
    baskets, meta = build_baskets(df, country="United Kingdom", top_items=top_items)

    # Apriori
    t0 = time.perf_counter()
    ap_itemsets = _apriori(baskets, min_support=min_support, max_len=max_len)
    ap_rules = _generate_rules(ap_itemsets, min_confidence=min_confidence, min_lift=min_lift)
    ap_ms = (time.perf_counter() - t0) * 1000.0

    # FP-Growth
    t0 = time.perf_counter()
    fp_itemsets = _fpgrowth(baskets, min_support=min_support, max_len=max_len)
    fp_rules = _generate_rules(fp_itemsets, min_confidence=min_confidence, min_lift=min_lift)
    fp_ms = (time.perf_counter() - t0) * 1000.0

    ap_rules.to_csv(RULES_APRIORI_PATH, index=False)
    fp_rules.to_csv(RULES_FPGROWTH_PATH, index=False)

    comparison = [
        {
            "algorithm": "Apriori (Bitmask)",
            "frequent_itemsets": int(len(ap_itemsets)),
            "rules_found": int(len(ap_rules)),
            "avg_lift": round(float(ap_rules["lift"].mean()), 3) if len(ap_rules) else 0.0,
            "max_lift": round(float(ap_rules["lift"].max()), 3) if len(ap_rules) else 0.0,
            "runtime_ms": round(float(ap_ms), 2),
        },
        {
            "algorithm": "FP-Growth (FP-Tree)",
            "frequent_itemsets": int(len(fp_itemsets)),
            "rules_found": int(len(fp_rules)),
            "avg_lift": round(float(fp_rules["lift"].mean()), 3) if len(fp_rules) else 0.0,
            "max_lift": round(float(fp_rules["lift"].max()), 3) if len(fp_rules) else 0.0,
            "runtime_ms": round(float(fp_ms), 2),
        },
    ]

    itemset_sizes = Counter(len(fs) for fs in fp_itemsets.keys())

    return ap_rules, fp_rules, {
        "meta": meta,
        "parameters": {
            "min_support": min_support,
            "min_confidence": min_confidence,
            "min_lift": min_lift,
            "max_len": max_len,
        },
        "comparison": comparison,
        "exact_match_itemsets": int(len(ap_itemsets)) == int(len(fp_itemsets)),
        "itemset_size_distribution": {str(k): int(v) for k, v in sorted(itemset_sizes.items())},
        "top_rules": fp_rules.head(15).to_dict(orient="records"),
    }
