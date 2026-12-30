import itertools
from hei_cubic import TEXT, vector, images, dval
total = 0; weak = []; norm = 0
for name, l, r in TEXT:
    if name == "SA":
        total += len(images(vector(l, r))); continue
    for w in images(vector(l, r)):
        total += 1; norm = max(norm, sum(abs(c) for c in w.values()))
        if not any(dval(w, frozenset(T)) < 0 for T in itertools.combinations(range(5), 3)):
            weak.append(name)
print("facets", total, "| without a triple of negative d_T:", len(weak), "| largest sum of |c|:", norm)
