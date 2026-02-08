"""
Vehicle Routing Problem (VRP) using Google OR-Tools
Metaheuristic approach with Guided Local Search
"""

import numpy as np
from scipy.spatial.distance import pdist, squareform
import matplotlib.pyplot as plt
import time
from ortools.constraint_solver import routing_enums_pb2
from ortools.constraint_solver import pywrapcp

# Same parameters as vrp_mip.py
RANDOM_SEED = 42
N_CLIENTS = 20
N_VEHICLES = 8
VEHICLE_CAPACITY = 30
DEMAND_MIN = 1
DEMAND_MAX = 10
COORD_MIN = 0.0
COORD_MAX = 1.0
SOLVER_TIME_LIMIT = 10  # 10 seconds for small instance
PLOT_FIGURE_SIZE = (12, 8)
DEPOT_COLOR = 'red'
CLIENT_COLOR = 'blue'
DEPOT_MARKER_SIZE = 300
CLIENT_MARKER_SIZE = 100

def generate_instance(n_clients, seed=None):
    """Generate VRP instance - same as vrp_mip.py"""
    if seed is not None:
        np.random.seed(seed)
    
    n_nodes = n_clients + 1
    coordinates = np.random.uniform(COORD_MIN, COORD_MAX, size=(n_nodes, 2))
    demands = np.random.randint(DEMAND_MIN, DEMAND_MAX + 1, size=n_nodes)
    demands[0] = 0
    distances = squareform(pdist(coordinates, metric='euclidean'))
    
    return coordinates, demands, distances


def create_data_model(coordinates, demands, distances, n_vehicles, capacity):
    """Create data model for OR-Tools"""
    data = {}
    data['distance_matrix'] = (distances * 1000).astype(int)  # Scale to integers
    data['demands'] = demands.astype(int).tolist()
    data['vehicle_capacities'] = [capacity] * n_vehicles
    data['num_vehicles'] = n_vehicles
    data['depot'] = 0
    data['coordinates'] = coordinates
    return data


def create_distance_callback(data, manager):
    """Create distance callback for OR-Tools"""
    distance_matrix = data['distance_matrix']
    
    def distance_callback(from_index, to_index):
        from_node = manager.IndexToNode(from_index)
        to_node = manager.IndexToNode(to_index)
        return distance_matrix[from_node][to_node]
    
    return distance_callback


def create_demand_callback(data, manager):
    """Create demand callback for OR-Tools"""
    demands = data['demands']
    
    def demand_callback(from_index):
        from_node = manager.IndexToNode(from_index)
        return int(demands[from_node])
    
    return demand_callback


def solve_vrp_ortools(data):
    """Solve VRP using OR-Tools"""
    print("\nCreating OR-Tools routing model...")
    
    # Create routing index manager
    manager = pywrapcp.RoutingIndexManager(
        len(data['distance_matrix']),
        data['num_vehicles'],
        data['depot']
    )
    
    # Create routing model
    routing = pywrapcp.RoutingModel(manager)
    
    # Create and register distance callback
    distance_callback = create_distance_callback(data, manager)
    transit_callback_index = routing.RegisterTransitCallback(distance_callback)
    
    # Set arc cost evaluator
    routing.SetArcCostEvaluatorOfAllVehicles(transit_callback_index)
    
    # Add capacity constraint
    demand_callback = create_demand_callback(data, manager)
    demand_callback_index = routing.RegisterUnaryTransitCallback(demand_callback)
    
    routing.AddDimensionWithVehicleCapacity(
        demand_callback_index,
        0,  # null capacity slack
        data['vehicle_capacities'],  # vehicle maximum capacities
        True,  # start cumul to zero
        'Capacity'
    )
    
    # Set search parameters
    print("Configuring search parameters...")
    search_parameters = pywrapcp.DefaultRoutingSearchParameters()
    search_parameters.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    )
    search_parameters.local_search_metaheuristic = (
        routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    )
    search_parameters.time_limit.FromSeconds(SOLVER_TIME_LIMIT)
    search_parameters.log_search = False  # Disable verbose logging
    
    # Solve
    print("\nSolving VRP with OR-Tools...")
    print("="*70)
    start_time = time.time()
    solution = routing.SolveWithParameters(search_parameters)
    solve_time = time.time() - start_time
    print("="*70)
    
    return manager, routing, solution, solve_time


def extract_routes(data, manager, routing, solution):
    """Extract routes from OR-Tools solution"""
    routes = []
    total_distance = 0
    total_load = 0
    
    print("\n" + "="*70)
    print("SOLUTION SUMMARY")
    print("="*70)
    
    for vehicle_id in range(data['num_vehicles']):
        index = routing.Start(vehicle_id)
        route = [0]
        route_distance = 0
        route_load = 0
        
        while not routing.IsEnd(index):
            node_index = manager.IndexToNode(index)
            route_load += data['demands'][node_index]
            previous_index = index
            index = solution.Value(routing.NextVar(index))
            route_distance += routing.GetArcCostForVehicle(
                previous_index, index, vehicle_id
            )
            node_index = manager.IndexToNode(index)
            route.append(node_index)
        
        if len(route) > 2:  # Vehicle was used (more than depot->depot)
            routes.append(route)
            route_distance_real = route_distance / 1000.0  # Scale back
            total_distance += route_distance_real
            total_load += route_load
            
            print(f"\nVehicle {len(routes)}:")
            print(f"  Route: {' -> '.join(map(str, route))}")
            print(f"  Load: {route_load} / {VEHICLE_CAPACITY}")
            print(f"  Distance: {route_distance_real:.4f}")
    
    print(f"\n{'='*70}")
    print(f"Total Distance: {total_distance:.4f}")
    print(f"Total Load: {total_load}")
    print(f"Vehicles Used: {len(routes)}")
    print(f"{'='*70}\n")
    
    return routes, total_distance


def plot_solution(coordinates, routes, demands, title="VRP Solution (OR-Tools)"):
    """Plot VRP solution"""
    plt.figure(figsize=PLOT_FIGURE_SIZE)
    
    # Plot depot
    plt.scatter(
        coordinates[0, 0], coordinates[0, 1],
        c=DEPOT_COLOR, s=DEPOT_MARKER_SIZE, marker='s',
        label='Depot', zorder=3, edgecolors='black', linewidths=2
    )
    
    # Plot clients
    clients = coordinates[1:]
    plt.scatter(
        clients[:, 0], clients[:, 1],
        c=CLIENT_COLOR, s=CLIENT_MARKER_SIZE, marker='o',
        label='Clients', zorder=2, edgecolors='black', linewidths=1
    )
    
    # Annotate clients
    for i in range(1, len(coordinates)):
        plt.annotate(
            f'{i}\n(d={int(demands[i])})',
            (coordinates[i, 0], coordinates[i, 1]),
            textcoords="offset points",
            xytext=(0, 10),
            ha='center',
            fontsize=8
        )
    
    # Plot routes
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
        
        # Add arrows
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
    plt.savefig('vrp_solution_ortools.png', dpi=150, bbox_inches='tight')
    print("Solution plot saved as 'vrp_solution_ortools.png'")
    plt.show()


def main():
    print("="*70)
    print("VEHICLE ROUTING PROBLEM (VRP) - OR-TOOLS SOLVER")
    print("="*70)
    print("\nProblem Parameters:")
    print(f"  Number of clients: {N_CLIENTS}")
    print(f"  Number of vehicles: {N_VEHICLES}")
    print(f"  Vehicle capacity: {VEHICLE_CAPACITY}")
    print(f"  Demand range: [{DEMAND_MIN}, {DEMAND_MAX}]")
    print(f"  Random seed: {RANDOM_SEED}")
    
    # Generate instance (same as MIP)
    print("\nGenerating problem instance...")
    coordinates, demands, distances = generate_instance(N_CLIENTS, seed=RANDOM_SEED)
    
    print(f"  Demands: {demands}")
    print(f"  Total demand: {sum(demands)}")
    print(f"  Total capacity: {VEHICLE_CAPACITY * N_VEHICLES}")
    
    if sum(demands) > VEHICLE_CAPACITY * N_VEHICLES:
        print("  ERROR: Problem is infeasible! Total demand exceeds total capacity.")
        return
    
    # Create data model for OR-Tools
    data = create_data_model(coordinates, demands, distances, N_VEHICLES, VEHICLE_CAPACITY)
    
    # Solve with OR-Tools
    manager, routing, solution, solve_time = solve_vrp_ortools(data)
    
    if solution:
        print(f"\nSolution found in {solve_time:.2f} seconds")
        
        # Extract and display routes
        routes, total_distance = extract_routes(data, manager, routing, solution)
        
        # Plot solution
        print("Creating visualization...")
        plot_solution(
            coordinates, routes, demands,
            title=f"VRP Solution (OR-Tools) - {N_CLIENTS} Clients, {N_VEHICLES} Vehicles"
        )
        
        print("\nDone!")
    else:
        print("\nNo solution found!")


if __name__ == "__main__":
    main()
