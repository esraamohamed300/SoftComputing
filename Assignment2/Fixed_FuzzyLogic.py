# Fuzzification

def membership(x, a, b, c, d):

    if x <= a or x >= d:
        return 0

    elif b <= x <= c:
        return 1

    elif a < x < b:
        return (x - a) / (b - a)

    else:
        return (d - x) / (d - c)


dirt = 35
fabric = 25

# Dirt
dirt_small = membership(dirt, 0, 0, 20, 40)
dirt_medium = membership(dirt, 20, 40, 60, 80)
dirt_large = membership(dirt, 60, 80, 100, 100)

# Fabric
fabric_soft = membership(fabric, 0, 0, 20, 40)
fabric_ordinary = membership(fabric, 20, 40, 60, 80)
fabric_stiff = membership(fabric, 60, 80, 100, 100)

print("Dirt:")
print(dirt_small, dirt_medium, dirt_large)

print("Fabric:")
print(fabric_soft, fabric_ordinary, fabric_stiff)


# Rules Evaluation
# R1: If dirt is small AND fabric is soft -> very small
R1 = min(dirt_small, fabric_soft)

# R2: If dirt is medium AND fabric is ordinary -> standard
R2 = min(dirt_medium, fabric_ordinary)

# R3: If (dirt small AND fabric NOT soft)
# OR (dirt medium AND fabric soft) -> small

part1 = min(dirt_small, 1 - fabric_soft)
part2 = min(dirt_medium, fabric_soft)

R3 = max(part1, part2)

# R4: If dirt is medium AND fabric is stiff -> large
R4 = min(dirt_medium, fabric_stiff)

# R5: If dirt is large AND fabric NOT soft -> very large
R5 = min(dirt_large, 1 - fabric_soft)

# R6: If dirt is large AND fabric is soft -> standard
R6 = min(dirt_large, fabric_soft)


print("\nRules:")
print("R1 =", R1)
print("R2 =", R2)
print("R3 =", R3)
print("R4 =", R4)
print("R5 =", R5)
print("R6 =", R6)


# Defuzzification - Weighted Average Method
# Output peaks
very_small_peak = 0
small_peak = 15
standard_peak = 30
large_peak = 45
very_large_peak = 60

# Weighted Average
numerator = (
    R1 * very_small_peak +
    R2 * standard_peak +
    R3 * small_peak +
    R4 * large_peak +
    R5 * very_large_peak +
    R6 * standard_peak
)

denominator = R1 + R2 + R3 + R4 + R5 + R6

if denominator != 0:
    wash_time = numerator / denominator
    print("\nWashing Time =", wash_time, "minutes")
else:
    print("No rule was activated")