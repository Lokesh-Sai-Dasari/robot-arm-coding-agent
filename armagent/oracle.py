"""Hand-written solutions, written against the same API the model gets. They show every task is solvable
in the simulator and that the success checks are fair."""

FREE = '''
def free_spot(avoid=(), min_d=0.10):
    best, best_d = None, -1
    for i in range(9):
        for j in range(13):
            x, y = 0.33 + i * 0.04, -0.31 + j * 0.05
            pts = [position(o)[:2] for o in objects()] + list(avoid)
            d = min(math.hypot(x - p[0], y - p[1]) for p in pts)
            if d > best_d:
                best, best_d = (x, y), d
    return best
'''

SOLUTIONS = {
    "red_on_blue": "pick('red_block'); place_on('blue_block')",
    "tower": "pick('green_block'); place_on('blue_block'); pick('red_block'); place_on('green_block')",
    "all_in_green": "x, y = zone('green_zone')\nfor b in objects():\n    pick(b); place(x, y)",
    "match_zones": "for b in objects():\n    pick(b); place(*zone(b.replace('block', 'zone')))",
    "row": FREE + '''
names = ['red_block', 'green_block', 'blue_block']
for x in [0.36 + 0.02 * k for k in range(16)]:
    targets = [(x, 0.1 - 0.1 * k) for k in range(3)]
    if all(math.hypot(position(o)[0] - t[0], position(o)[1] - t[1]) > 0.07 or o == n
           for n, t in zip(names, targets) for o in objects()):
        break
for n, t in zip(names, targets):
    pick(n); place(*t)
''',
    "farthest_to_red": "far = max(objects(), key=lambda n: math.hypot(position(n)[0], position(n)[1]))\n"
                       "pick(far); place(*zone('red_zone'))",
    "swap": FREE + '''
r, b = position('red_block')[:2], position('blue_block')[:2]
pick('red_block'); place(*free_spot(avoid=[r, b]))
pick('blue_block'); place(*r)
pick('red_block'); place(*b)
''',
    "unstack": FREE + '''
for _ in range(2):
    top = max(objects(), key=lambda n: position(n)[2])
    pick(top); place(*free_spot())
''',
    "ordered_tower": "pick('blue_block'); place(*zone('blue_zone'))\npick('green_block'); place_on('blue_block')\n"
                     "pick('red_block'); place_on('green_block')",
}
