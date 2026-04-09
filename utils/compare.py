import sys

def load(path):
    d = {}
    with open(path) as f:
        for line in f:
            name, label = line.strip().rsplit(',', 1)
            d[name.strip()] = int(label.strip())
    return d

a = load(sys.argv[1])
b = load(sys.argv[2])

common = set(a) & set(b)
match = sum(1 for k in common if a[k] == b[k])

print(f"Common images: {len(common)}")
print(f"Matching labels: {match}")
print(f"Accuracy: {match/len(common)*100:.2f}%")