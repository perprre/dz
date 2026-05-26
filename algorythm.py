import numpy as np
import matplotlib.pyplot as plt
import random
import sys

sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')

class GeneticTSP:
    def __init__(self, cities, pop_size=100, generations=500, mutation_rate=0.01):
        self.cities = cities
        self.pop_size = pop_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.n_cities = len(cities)
        self.population = [self._create_route() for _ in range(pop_size)]

    def _create_route(self):
        return list(np.random.permutation(self.n_cities))

    def distance(self, route):
        dist = 0
        for i in range(self.n_cities - 1):
            dist += np.linalg.norm(self.cities[route[i]] - self.cities[route[i+1]])
        dist += np.linalg.norm(self.cities[route[-1]] - self.cities[route[0]])
        return dist

    def fitness(self, route):
        return 1.0 / self.distance(route)

    def select(self, population, fitness_scores):
        total_fitness = sum(fitness_scores)
        probs = [f / total_fitness for f in fitness_scores]
        return random.choices(population, weights=probs, k=2)

    def crossover(self, parent1, parent2):
        start, end = sorted(random.sample(range(self.n_cities), 2))
        child = [None] * self.n_cities
        child[start:end] = parent1[start:end]
        p2_filtered = [gene for gene in parent2 if gene not in child]
        idx = 0
        for i in range(self.n_cities):
            if child[i] is None:
                child[i] = p2_filtered[idx]
                idx += 1
        return child

    def mutate(self, route):
        if random.random() < self.mutation_rate:
            i, j = random.sample(range(self.n_cities), 2)
            route[i], route[j] = route[j], route[i]
        return route

    def plot_current_best(self, route, distance, gen):
        plt.figure(figsize=(10, 6))
        plt.scatter(self.cities[:, 0], self.cities[:, 1], color='red', zorder=2)
        # Теперь route - это список, операция + работает корректно
        path_indices = route + [route[0]]
        path = self.cities[path_indices]
        plt.plot(path[:, 0], path[:, 1], 'b-', alpha=0.6, zorder=1)
        plt.title(f"Поколение: {gen} | Дистанция: {distance:.2f}")
        plt.xlabel("X")
        plt.ylabel("Y")
        plt.show()

    def run(self, verbose=True, visualize_step=100):
        best_route = None
        best_dist = float('inf')

        for gen in range(self.generations + 1):
            fitness_scores = [self.fitness(route) for route in self.population]
            current_best_idx = np.argmax(fitness_scores)
            current_best_dist = self.distance(self.population[current_best_idx])

            if current_best_dist < best_dist:
                best_dist = current_best_dist
                best_route = self.population[current_best_idx].copy()

            if verbose and gen % 100 == 0:
                print(f"Поколение {gen}: Лучшая дистанция = {best_dist:.2f}")

            if visualize_step and gen % visualize_step == 0:
                self.plot_current_best(best_route, best_dist, gen)

            new_population = []
            for _ in range(self.pop_size):
                p1, p2 = self.select(self.population, fitness_scores)
                child = self.crossover(p1, p2)
                child = self.mutate(child)
                new_population.append(child)

            self.population = new_population

        return best_route, best_dist

def main():
    np.random.seed(42)
    city_coords = np.random.rand(25, 2) * 100
    ga = GeneticTSP(city_coords, pop_size=200, generations=1000, mutation_rate=0.05)
    best_path, min_dist = ga.run(verbose=True, visualize_step=50)
    print(f"Оптимальный маршрут: {best_path}")
    print(f"Минимальная дистанция: {min_dist:.2f}")

if __name__ == '__main__':
    main()