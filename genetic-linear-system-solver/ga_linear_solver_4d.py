import random

print("Enter 3 equations with variables x, y, z (example: 2*x + y - z = 5):")

equation1 = input("please enter the equation 1: ").replace(" ", "")
equation2 = input("please enter the equation 2: ").replace(" ", "")
equation3 = input("please enter the equation 3: ").replace(" ", "")
equation4 = input("please enter the equation 4: ").replace(" ", "")

def fitness(equations, x, y, z, t):
    total_error = 0
    for eq in equations:
        left, right = eq.replace(" ", "").split("=")
        try:
            result = eval(left, {}, {'x': x, 'y': y, 'z': z, 't':t})
            error = abs(result - float(right))
        except ZeroDivisionError:
            error = 1e6
        total_error += error
    return 1 / (1 + total_error)


def population_fitness(population, equations):
    return [(x, y, z, t, fitness(equations, x, y, z , t)) for (x, y, z , t) in population]

def selection(population_with_fitness):
    total_fitness = sum(f for *_, f in population_with_fitness)
    probabilities = [f / total_fitness for *_, f in population_with_fitness]
    cumulative_probs = []
    cumulative = 0
    for p in probabilities:
        cumulative += p
        cumulative_probs.append(cumulative)
    r = random.random()
    for i, cp in enumerate(cumulative_probs):
        if r <= cp:
            return population_with_fitness[i]

def select_parents(population_with_fitness):
    parent1 = selection(population_with_fitness)
    while True:
        parent2 = selection(population_with_fitness)
        if parent2 != parent1:
            break
    return parent1, parent2

def children(t1, t2):
    children_list = []
    for _ in range(4):  
        x = random.choice([t1[0], t2[0]])
        y = random.choice([t1[1], t2[1]])
        z = random.choice([t1[2], t2[2]])
        t = random.choice([t1[3], t2[3]])

        if random.random() < 0.5:
            choice = random.choice(['x', 'y', 'z' , 't'])
            if choice == 'x':
                x += random.uniform(-0.5, 0.5)
            elif choice == 'y':
                y += random.uniform(-0.5, 0.5)
            elif choice == 'z':
                z += random.uniform(-0.5, 0.5)
            else:
                t += random.uniform(-0.5, 0.5)

        children_list.append((x, y, z, t))
    return children_list

population_size = 200
elite_size = 3
generation_count = 5000

population = [(random.uniform(0, 10), random.uniform(0, 10), random.uniform(0, 10) , random.uniform(0, 10)) for _ in range(population_size)]

best = None
best_fit = -1

equations = [equation1, equation2, equation3 , equation4]

for _ in range(generation_count):
    pop_with_fit = population_fitness(population, equations)

    for x, y,z,t, fit in pop_with_fit:
        if fit > best_fit:
            best_fit = fit
            best = (x, y, z, t)

    # مرتب‌سازی و انتخاب بهترینا
    pop_with_fit.sort(key=lambda t: t[4], reverse=True)
    elites = [t[:4] for t in pop_with_fit[:elite_size]]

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

print(f"x = {best[0]:.4f}, y = {best[1]:.4f}, z = {best[2]:.4f} , t = {best[3]:.4f}  | Accuracy = %{best_fit*100:.4f}")
