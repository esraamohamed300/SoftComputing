def membership(x, points):
    # Trapezoidal or Triangle Membership Function
    if len(points) == 4:
        a, b, c, d = points
        if x <= a or x >= d:
            return 0
        elif b <= x <= c:
            return 1
        elif a < x < b:
            return (x - a) / (b - a)
        else:
            return (d - x) / (d - c)
    else:
        raise ValueError("Membership function must have 4 points")


# Input values
inputs = {
    "dirt": 35,
    "fabric": 25
}
# Input Membership Functions
input_sets = {
    "dirt": {
        "small": (0, 0, 20, 40),
        "medium": (20, 40, 60, 80),
        "large": (60, 80, 100, 100)
    },
    "fabric": {
        "soft": (0, 0, 20, 40),
        "ordinary": (20, 40, 60, 80),
        "stiff": (60, 80, 100, 100)
    }
}

# Fuzzification
memberships = {}
for variable, value in inputs.items():

    for set_name, points in input_sets[variable].items():

        key = variable + "_" + set_name

        memberships[key] = membership(value, points)

        print(key, "=", memberships[key])


# Rule Inference

def evaluate(expression, memberships):

# R1: If dirt is small AND fabric is soft -> very small

    # If expression is a membership name
    if isinstance(expression, str):
        return memberships[expression]

    operator = expression[0]

    # NOT
    if operator == "NOT":
        return 1 - evaluate(expression[1], memberships)

    # AND
    elif operator == "AND":
        return min(
            evaluate(expression[1], memberships),
            evaluate(expression[2], memberships)
        )

    # OR
    elif operator == "OR":
        return max(
            evaluate(expression[1], memberships),
            evaluate(expression[2], memberships)
        )


rules = [

    {
        "name": "R1",
        "condition": ("AND", "dirt_small", "fabric_soft"),
        "output": "very_small"
    },

    {
        "name": "R2",
        "condition": ("AND", "dirt_medium", "fabric_ordinary"),
        "output": "standard"
    },

    {
        "name": "R3",
        "condition": (
            "OR",
            ("AND", "dirt_small", ("NOT", "fabric_soft")),
            ("AND", "dirt_medium", "fabric_soft")
        ),
        "output": "small"
    },

    {
        "name": "R4",
        "condition": ("AND", "dirt_medium", "fabric_stiff"),
        "output": "large"
    },

    {
        "name": "R5",
        "condition": ("AND", "dirt_large", ("NOT", "fabric_soft")),
        "output": "very_large"
    },

    {
        "name": "R6",
        "condition": ("AND", "dirt_large", "fabric_soft"),
        "output": "standard"
    }
]

rule_strengths = {}
for rule in rules:

    strength = evaluate(rule["condition"], memberships)
    output = rule["output"]

    if output not in rule_strengths:
        rule_strengths[output] = strength

    else:
        rule_strengths[output] = max(
            rule_strengths[output],
            strength
        )

print(rule_strengths)



# De_Fuzzification
time_sets = {
    "very_small": (0, 0, 0, 15),
    "small": (0, 15, 15, 30),
    "standard": (15, 30, 30, 45),
    "large": (30, 45, 45, 60),
    "very_large": (45, 60, 60, 60)
}

def centroid(points):
    a, b, c, d = points
    return (a + b + c + d) / len(points)


output_centroids = {}
for output, points in time_sets.items():
    output_centroids[output] = centroid(points)

print(output_centroids)


numerator = 0
denominator = 0
for output, strength in rule_strengths.items():
    numerator += strength * output_centroids[output]
    denominator += strength

if denominator != 0:
    crisp_value = numerator / denominator
    print("Washing Time =", crisp_value)
else:
    print("No rule was activated")