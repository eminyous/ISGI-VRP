"""
Vehicle Routing Problem (VRP) using Mixed Integer Programming (MIP)
Three-Index Vehicle Flow Formulation with Subtour Elimination
"""

import numpy as np
from scipy.spatial.distance import pdist, squareform
import matplotlib.pyplot as plt
import networkx as nx
import pyomo.environ as pyo
from pyomo.contrib.appsi.solvers.highs import Highs

RANDOM_SEED = 42
N_CLIENTS = 20
N_VEHICLES = 8
VEHICLE_CAPACITY = 30
DEMAND_MIN = 1
DEMAND_MAX = 10
COORD_MIN = 0.0
COORD_MAX = 1.0
SOLVER_TIME_LIMIT = 300
SOLVER_REL_GAP = 1e-6
SOLVER_MIP_HEURISTIC_EFFORT = 0.2
SOLVER_DETECT_SYMMETRY = True
SOLVER_LOG_FILE = "Highs.log"
PLOT_FIGURE_SIZE = (12, 8)
DEPOT_COLOR = 'red'
CLIENT_COLOR = 'blue'
DEPOT_MARKER_SIZE = 300
CLIENT_MARKER_SIZE = 100

def generate_instance(n_clients, seed=None):
    if seed is not None:
        np.random.seed(seed)
    
    n_nodes = n_clients + 1
    coordinates = np.random.uniform(COORD_MIN, COORD_MAX, size=(n_nodes, 2))
    demands = np.random.randint(DEMAND_MIN, DEMAND_MAX + 1, size=n_nodes)
    demands[0] = 0
    distances = squareform(pdist(coordinates, metric='euclidean'))
    
    return coordinates, demands, distances


def create_vrp_model(n_nodes, n_vehicles, distances, demands, capacity):
    model = pyo.ConcreteModel()
    
    model.V = pyo.Set(initialize=range(n_nodes))
    model.A = pyo.Set(initialize=[(i, j) for i in model.V for j in model.V if i != j])
    model.K = pyo.Set(initialize=range(n_vehicles))
    
    model.Q = pyo.Param(initialize=capacity)
    model.q = pyo.Param(model.V, initialize={i: demands[i] for i in model.V})
    model.c = pyo.Param(model.A, initialize={(i, j): distances[i, j] for (i, j) in model.A})
    
    model.x = pyo.Var(model.A, model.K, within=pyo.Binary)
    model.y = pyo.Var(model.V, model.K, within=pyo.Binary)
    
    model.obj = pyo.Objective(
        expr=sum(model.x[i, j, k] * model.c[i, j] for (i, j) in model.A for k in model.K),
        sense=pyo.minimize
    )

    def depot_in_rule(model):
        return sum(model.x[j, 0, k] for j in model.V if j != 0 for k in model.K) == n_vehicles

    model.depot_in = pyo.Constraint(rule=depot_in_rule)

    def depot_out_rule(model):
        return sum(model.x[0, j, k] for j in model.V if j != 0 for k in model.K) == n_vehicles

    model.depot_out = pyo.Constraint(rule=depot_out_rule)

    def arcs_in_rule(model, i):
        if i == 0:
            return pyo.Constraint.Skip
        return sum(model.x[j, i, k] for j in model.V if j != i for k in model.K) == 1
    
    model.arcs_in = pyo.Constraint(model.V, rule=arcs_in_rule)
    
    def arcs_out_rule(model, i):
        if i == 0:
            return pyo.Constraint.Skip
        return sum(model.x[i, j, k] for j in model.V if j != i for k in model.K) == 1
    
    model.arcs_out = pyo.Constraint(model.V, rule=arcs_out_rule)
    
    def vehicle_assignment_rule(model, i, k):
        if i == 0:
            return pyo.Constraint.Skip
        return sum(model.x[j, i, k] for j in model.V if j != i) == model.y[i, k]
    
    model.vehicle_assignment_in = pyo.Constraint(model.V, model.K, rule=vehicle_assignment_rule)
    
    def vehicle_assignment_out_rule(model, i, k):
        if i == 0:
            return pyo.Constraint.Skip
        return sum(model.x[i, j, k] for j in model.V if j != i) == model.y[i, k]
    
    model.vehicle_assignment_out = pyo.Constraint(model.V, model.K, rule=vehicle_assignment_out_rule)
    
    def capacity_rule(model, k):
        return sum(model.y[i, k] * model.q[i] for i in model.V if i != 0) <= model.Q
    
    model.capacity_constraint = pyo.Constraint(model.K, rule=capacity_rule)
    model.subtour_constraints = pyo.ConstraintList()
    
    return model


def find_active_arcs(model):
    arcs = []
    for (i, j) in model.A:
        for k in model.K:
            if model.x[i, j, k].value is not None and np.isclose(model.x[i, j, k].value, 1.0):
                arcs.append((i, j))
    return arcs


def find_subtours(arcs):
    G = nx.DiGraph(arcs)
    return list(nx.strongly_connected_components(G))


def eliminate_subtours(model, subtours):
    n_nodes = len(model.V)
    added_constraints = False
    
    for S in subtours:
        if len(S) == n_nodes or S == {0} or 0 in S:
            continue
        
        print(f"  Found subtour: {sorted(S)}")
        
        for k in model.K:
            for v in S:
                model.subtour_constraints.add(
                    sum(
                        model.x[i, j, k]
                        for i in S
                        for j in model.V
                        if j not in S and (i, j) in model.A
                    ) >= model.y[v, k]
                )
        
        added_constraints = True
    
    return added_constraints


def solve_vrp(model, solver, max_iterations=100):
    iteration = 0
    print("Starting VRP solution procedure with subtour elimination...")
    
    while iteration < max_iterations:
        iteration += 1
        print(f"\nIteration {iteration}:")
        print("  Solving...")
        solution = solver.solve(model)
        
        term_cond = str(solution.termination_condition)
        
        if 'infeasible' in term_cond.lower():
            print("  Error: Model is infeasible!")
            raise RuntimeError("Infeasible model")
        
        if 'optimal' in term_cond.lower():
            solver.load_vars()
            print(f"  Objective value: {model.obj():.4f}")
            
            arcs = find_active_arcs(model)
            
            subtours = find_subtours(arcs)
            constraints_added = eliminate_subtours(model, subtours)
            
            if not constraints_added:
                print("  No subtours found. Solution is valid!")
                break
        else:
            print(f"  Warning: Unexpected solver status - {term_cond}")
            break
    
    if iteration >= max_iterations:
        print(f"\nWarning: Maximum iterations ({max_iterations}) reached.")
    else:
        print(f"\nSolution found in {iteration} iterations.")
    
    return solution, iteration


def extract_routes(model, n_vehicles):
    routes = []
    
    print("\nExtracting routes for each vehicle:")
    for k in model.K:
        vehicle_arcs = []
        for (i, j) in model.A:
            val = model.x[i, j, k].value
            if val is not None and np.isclose(val, 1.0):
                vehicle_arcs.append((i, j))
        
        if not vehicle_arcs:
            continue
        
        print(f"  Vehicle {k}: arcs = {vehicle_arcs}")
        
        # A vehicle might make multiple trips, so extract all trips
        remaining_arcs = vehicle_arcs.copy()
        trips = []
        
        while remaining_arcs:
            # Find an arc leaving depot
            start_arc = None
            for idx, (i, j) in enumerate(remaining_arcs):
                if i == 0:
                    start_arc = (i, j)
                    remaining_arcs.pop(idx)
                    break
            
            if start_arc is None:
                print(f"    Warning: Remaining arcs but no depot exit: {remaining_arcs}")
                break
            
            route = [0, start_arc[1]]
            current = start_arc[1]
            
            # Follow the route until back to depot
            max_iters = 100
            iter_count = 0
            while iter_count < max_iters:
                iter_count += 1
                next_node = None
                for idx, (i, j) in enumerate(remaining_arcs):
                    if i == current:
                        next_node = j
                        remaining_arcs.pop(idx)
                        break
                
                if next_node is None:
                    print(f"    Warning: Broken route at node {current}")
                    break
                
                route.append(next_node)
                
                if next_node == 0:
                    break
                    
                current = next_node
            
            if len(route) >= 3 and route[-1] == 0:
                trips.append(route)
                print(f"    Trip: {' -> '.join(map(str, route))}")
            else:
                print(f"    Incomplete trip: {route}")
        
        # Add all trips for this vehicle
        routes.extend(trips)
    
    return routes


def plot_solution(coordinates, routes, demands, title="VRP Solution"):
    plt.figure(figsize=PLOT_FIGURE_SIZE)
    
    plt.scatter(
        coordinates[0, 0], coordinates[0, 1],
        c=DEPOT_COLOR, s=DEPOT_MARKER_SIZE, marker='s',
        label='Depot', zorder=3, edgecolors='black', linewidths=2
    )
    
    clients = coordinates[1:]
    plt.scatter(
        clients[:, 0], clients[:, 1],
        c=CLIENT_COLOR, s=CLIENT_MARKER_SIZE, marker='o',
        label='Clients', zorder=2, edgecolors='black', linewidths=1
    )
    
    for i in range(1, len(coordinates)):
        plt.annotate(
            f'{i}\n(d={int(demands[i])})',
            (coordinates[i, 0], coordinates[i, 1]),
            textcoords="offset points",
            xytext=(0, 10),
            ha='center',
            fontsize=8
        )
    
    colors = plt.cm.Set3(np.linspace(0, 1, len(routes)))
    
    for idx, route in enumerate(routes):
        if len(route) <= 2:
            continue
        
        route_load = sum(demands[i] for i in route if i != 0)
        route_coords = coordinates[route]
        plt.plot(
            route_coords[:, 0], route_coords[:, 1],
            'o-', color=colors[idx], linewidth=2, markersize=4,
            label=f'Vehicle {idx + 1} (load={route_load})',
            alpha=0.7
        )
        
        for i in range(len(route) - 1):
            dx = coordinates[route[i+1], 0] - coordinates[route[i], 0]
            dy = coordinates[route[i+1], 1] - coordinates[route[i], 1]
            plt.arrow(
                coordinates[route[i], 0], coordinates[route[i], 1],
                dx * 0.8, dy * 0.8,
                head_width=0.02, head_length=0.02,
                fc=colors[idx], ec=colors[idx], alpha=0.5
            )
    
    plt.xlabel('X Coordinate')
    plt.ylabel('Y Coordinate')
    plt.title(title)
    plt.legend(loc='best', fontsize=9)
    plt.grid(True, alpha=0.3)
    plt.axis('equal')
    plt.tight_layout()
    plt.savefig('vrp_solution.png', dpi=150, bbox_inches='tight')
    print("\nSolution plot saved as 'vrp_solution.png'")
    plt.show()


def print_solution_summary(routes, demands, distances):
    print("\n" + "="*70)
    print("SOLUTION SUMMARY")
    print("="*70)
    
    total_distance = 0
    
    for idx, route in enumerate(routes):
        if len(route) <= 2:
            continue
        
        route_load = sum(demands[i] for i in route if i != 0)
        route_distance = sum(distances[route[i], route[i+1]] for i in range(len(route) - 1))
        total_distance += route_distance
        
        print(f"\nVehicle {idx + 1}:")
        print(f"  Route: {' -> '.join(map(str, route))}")
        print(f"  Load: {route_load} / {VEHICLE_CAPACITY}")
        print(f"  Distance: {route_distance:.4f}")
    
    print(f"\n{'='*70}")
    print(f"Total Distance: {total_distance:.4f}")
    print(f"{'='*70}\n")


def main():
    print("="*70)
    print("VEHICLE ROUTING PROBLEM (VRP) - MIP SOLVER")
    print("="*70)
    print("\nProblem Parameters:")
    print(f"  Number of clients: {N_CLIENTS}")
    print(f"  Number of vehicles: {N_VEHICLES}")
    print(f"  Vehicle capacity: {VEHICLE_CAPACITY}")
    print(f"  Demand range: [{DEMAND_MIN}, {DEMAND_MAX}]")
    print(f"  Random seed: {RANDOM_SEED}")
    
    print("\nGenerating problem instance...")
    coordinates, demands, distances = generate_instance(N_CLIENTS, seed=RANDOM_SEED)
    n_nodes = N_CLIENTS + 1
    
    print(f"  Demands: {demands}")
    print(f"  Total demand: {sum(demands)}")
    print(f"  Total capacity: {VEHICLE_CAPACITY * N_VEHICLES}")
    if sum(demands) > VEHICLE_CAPACITY * N_VEHICLES:
        print("  ERROR: Problem is infeasible! Total demand exceeds total capacity.")
        return
    
    print("Creating Pyomo model...")
    model = create_vrp_model(n_nodes, N_VEHICLES, distances, demands, VEHICLE_CAPACITY)
    
    print("Initializing HiGHS solver...")
    solver = Highs()
    solver.config.load_solution = False
    solver.highs_options = {
        'log_file': SOLVER_LOG_FILE,
        'mip_heuristic_effort': SOLVER_MIP_HEURISTIC_EFFORT,
        'mip_detect_symmetry': SOLVER_DETECT_SYMMETRY,
        'mip_rel_gap': SOLVER_REL_GAP,
    }
    
    solve_vrp(model, solver)
    
    print("\nExtracting routes...")
    routes = extract_routes(model, N_VEHICLES)
    
    print_solution_summary(routes, demands, distances)
    
    print("Creating visualization...")
    plot_solution(
        coordinates, routes, demands,
        title=f"VRP Solution - {N_CLIENTS} Clients, {N_VEHICLES} Vehicles"
    )
    
    print("\nDone!")


if __name__ == "__main__":
    main()
