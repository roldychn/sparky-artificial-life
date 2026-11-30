"""Run unchanged PetBench scoring on five seeds outside the development set."""
import json
import statistics
import pet_bench_locked as bench

seeds = [4127, 5507, 6361, 7591, 9811]
means = {}
for name,cap,fn in bench.METRICS:
    values = []
    for seed in seeds:
        score = fn(seed)
        values.append(round(min(cap,score[0] if isinstance(score,tuple) else score),2))
    means[name] = dict(values=values,mean=round(statistics.mean(values),2))
print(json.dumps(dict(seeds=seeds,metrics=means,total=round(sum(x["mean"] for x in means.values()),2)),indent=2))
