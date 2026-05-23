import random

def parse_coeff(s):
    if s == '' or s == '+':
        return 1
    elif s == '-':
        return -1
    else:
        return int(s)

equation1 = input("please enter the equation 1: ").replace(" ", "")
equation2 = input("please enter the equation 2: ").replace(" ", "")

left1, right1 = equation1.split("=")
c1 = int(right1)
x_index1 = left1.find("x")
y_index1 = left1.find("y")
a1 = parse_coeff(left1[:x_index1])
b1 = parse_coeff(left1[x_index1+1:y_index1])

left2, right2 = equation2.split("=")
c2 = int(right2)
x_index2 = left2.find("x")
y_index2 = left2.find("y")
a2 = parse_coeff(left2[:x_index2])
b2 = parse_coeff(left2[x_index2+1:y_index2])

# تابع برازش 
def fitness(x, y):
    result1 = a1 * x + b1 * y
    result2 = a2 * x + b2 * y
    error = abs(result1 - c1) + abs(result2 - c2)
    return 1 / (1 + error)

def population_fitness(population):
    return [(x, y, fitness(x, y)) for (x, y) in population]

# انتخاب تصادفی یک فرد براساس روش رولت
def selection(population_with_fitness):
    total_fitness = sum(f for (_, _, f) in population_with_fitness)
    probabilities = [f / total_fitness for (_, _, f) in population_with_fitness]
    cumulative_probs = []
    cumulative = 0
    for p in probabilities:
        cumulative += p
        cumulative_probs.append(cumulative)
    r = random.random()
    for i, cp in enumerate(cumulative_probs):
        if r <= cp:
            return population_with_fitness[i]

# انتخاب دو والد متفاوت
def select_parents(population_with_fitness):
    parent1 = selection(population_with_fitness)
    while True:
        parent2 = selection(population_with_fitness)
        if parent2 != parent1:
            break
    return parent1, parent2

# تولید فرزند از دو والد
def children(t1, t2):
    children_list = []
    for _ in range(3):  
        x = random.choice([t1[0], t2[0]])
        y = random.choice([t1[1], t2[1]])
        if random.random() < 0.5:
            if random.choice([True, False]):
                x += random.uniform(-0.5, 0.5)
            else:
                y += random.uniform(-0.5, 0.5)
        children_list.append((x, y))
    return children_list


population_size = 250
elite_size = 4
generation_count = 6000

population = [(random.uniform(0, 10), random.uniform(0, 10)) for _ in range(population_size)]

best = None
best_fit = -1

for _ in range(generation_count):
    pop_with_fit = population_fitness(population)

    for x, y, fit in pop_with_fit:
        if fit > best_fit:
            best_fit = fit
            best = (x, y)

    # مرتب‌سازی و انتخاب بهترینا
    pop_with_fit.sort(key=lambda t: t[2], reverse=True)
    elites = [t[:2] for t in pop_with_fit[:elite_size]]

    # تولید نسل جدید
    new_population = elites.copy()
    while len(new_population) < population_size:
        t1, t2 = select_parents(pop_with_fit)
        children_list = children(t1, t2)
        for ch in children_list:
            if len(new_population) < population_size:
                new_population.append(ch)
            else:
                break


    population = new_population

print(f"x = {best[0]:.4f}, y = {best[1]:.4f} | Accuracy = %{best_fit * 100:.4f}")
