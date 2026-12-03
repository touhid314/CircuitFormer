import pandas as pd
import os

class AnalogGenieTokenizer:
    def __init__(self):
        self.counters = {
            'pmos4': 1,
            'nmos4': 1,
            'npn': 1,
            'pnp': 1,
            'resistor': 1,
            'capacitor': 1,
            'inductor': 1,
            'diode': 1,
            'XOR': 1,
            'PFD': 1,
            'INVERTER': 1,
            'TRANSMISSION_GATE': 1
        }
        
        # Define node types based on the component type
        self.node_types = {
            'pmos4': lambda i: [f'PM{i}', f'PM{i}_D', f'PM{i}_G', f'PM{i}_S', f'PM{i}_B'],
            'nmos4': lambda i: [f'NM{i}', f'NM{i}_D', f'NM{i}_G', f'NM{i}_S', f'NM{i}_B'],
            'npn': lambda i: [f'NPN{i}', f'NPN{i}_C', f'NPN{i}_B', f'NPN{i}_E'],
            'pnp': lambda i: [f'PNP{i}', f'PNP{i}_C', f'PNP{i}_B', f'PNP{i}_E'],
            'resistor': lambda i: [f'R{i}', f'R{i}_P', f'R{i}_N'],
            'capacitor': lambda i: [f'C{i}', f'C{i}_P', f'C{i}_N'],
            'inductor': lambda i: [f'L{i}', f'L{i}_P', f'L{i}_N'],
            'diode': lambda i: [f'DIO{i}', f'DIO{i}_P', f'DIO{i}_N'],
            'XOR': lambda i: [f'XOR{i}', f'XOR{i}_A', f'XOR{i}_B', f'XOR{i}_VDD', f'XOR{i}_VSS', f'XOR{i}_Y'],
            'PFD': lambda i: [f'PFD{i}', f'PFD{i}_A', f'PFD{i}_B', f'PFD{i}_QA', f'PFD{i}_QB', f'PFD{i}_VDD', f'PFD{i}_VSS'],
            'INVERTER': lambda i: [f'INVERTER{i}', f'INVERTER{i}_A', f'INVERTER{i}_Q', f'INVERTER{i}_VDD', f'INVERTER{i}_VSS'],
            'TRANSMISSION_GATE': lambda i: [f'TRANSMISSION_GATE{i}', f'TRANSMISSION_GATE{i}_A', f'TRANSMISSION_GATE{i}_B', f'TRANSMISSION_GATE{i}_C', f'TRANSMISSION_GATE{i}_VDD', f'TRANSMISSION_GATE{i}_VSS'],
        }

    def reset_counters(self):
         self.counters = {key: 1 for key in self.counters}

    def tokenize(self, netlist_data, ports):
        """
        Converts a netlist and ports into a token sequence (nodes) and connection matrix.
        
        Args:
            netlist_data (list): List of component definitions (parsed lines).
            ports (list): List of port names.
            
        Returns:
            tuple: (nodes, matrix)
        """
        self.reset_counters()
        
        # Initialize node list with ports
        nodes = ports[:]
        
        # Initialize component lists
        comp_lists = {
            'nmos4': [], 'pmos4': [], 'npn': [], 'pnp': [],
            'resistor': [], 'capacitor': [], 'inductor': [], 'diode': [],
            'XOR': [], 'PFD': [], 'INVERTER': [], 'TRANSMISSION_GATE': []
        }
        
        net_connections = []
        node_connection = []
        
        # Mapping standard SPICE prefixes to supported types
        prefix_map = {
            'R': 'resistor',
            'C': 'capacitor',
            'L': 'inductor',
            'D': 'diode',
            'M': 'nmos4', # Defaulting to NMOS if unknown
            'Q': 'npn',   # Defaulting to NPN if unknown
            # V and I are not in the original supported set, ignored or treated as open?
            # For connectivity, they connect nodes, but this tokenizer relies on component expansion.
            # We will skip expansion for unsupported types but still track net connections if strictly needed,
            # but usually for this embedding, we only care about the devices.
        }

        # First pass: Expand nodes
        for component in netlist_data:
            if not component: continue
            
            raw_type = component[-1]
            name = component[0]
            
            # Determine Component Type
            if raw_type in self.node_types:
                component_type = raw_type
            else:
                # Try inferring from name prefix
                prefix = name[0].upper()
                if prefix in prefix_map:
                    component_type = prefix_map[prefix]
                    # Special handling for Mosfets/BJTs if model name gives a hint?
                    # For now, sticking to simple prefix mapping to fix the error.
                    if prefix == 'Q' and '2N2907' in raw_type: # Simple check for the example
                         component_type = 'pnp'
                else:
                    print(f"Warning: Skipping unsupported component or source: {name} ({raw_type})")
                    continue

            # Expand nodes for the component
            nodes_to_add = self.node_types[component_type](self.counters[component_type])
            nodes.extend(nodes_to_add)
            
            # Store for second pass (matrix filling)
            # We store the *original* component line, but we need to know which type we decided on.
            # Let's tuple it: (internal_node_0, component_line, inferred_type)
            # Actually, existing logic uses comp_lists keyed by type.
            # We also need to know the *external nodes*. 
            # In standard SPICE: Name N1 N2 ... Value/Model
            # In AnalogGenie format: Name N1 N2 ... Type
            # We need to extract the nodes correctly.
            
            comp_lists[component_type].append({
                'internal_root': nodes_to_add[0],
                'original': component,
                'type': component_type
            })
            
            self.counters[component_type] += 1
        
        # Create an empty connection matrix
        matrix = pd.DataFrame(0, index=nodes, columns=nodes)
        
        # Helper to set symmetric 1s
        def set_conn(idx1, idx2):
            matrix.iloc[idx1, idx2] = 1
            matrix.iloc[idx2, idx1] = 1

        # Fill Internal Connections
        # NMOS4
        for item in comp_lists['nmos4']:
            root = item['internal_root']
            root_idx = nodes.index(root)
            for suffix in ['_D', '_G', '_S', '_B']:
                set_conn(root_idx, nodes.index(f'{root}{suffix}'))

        # PMOS4
        for item in comp_lists['pmos4']:
            root = item['internal_root']
            root_idx = nodes.index(root)
            for suffix in ['_D', '_G', '_S', '_B']:
                set_conn(root_idx, nodes.index(f'{root}{suffix}'))

        # NPN
        for item in comp_lists['npn']:
            root = item['internal_root']
            root_idx = nodes.index(root)
            for suffix in ['_C', '_B', '_E']:
                set_conn(root_idx, nodes.index(f'{root}{suffix}'))
                
        # PNP
        for item in comp_lists['pnp']:
            root = item['internal_root']
            root_idx = nodes.index(root)
            for suffix in ['_C', '_B', '_E']:
                set_conn(root_idx, nodes.index(f'{root}{suffix}'))

        # Resistor
        for item in comp_lists['resistor']:
            root = item['internal_root']
            root_idx = nodes.index(root)
            for suffix in ['_P', '_N']:
                set_conn(root_idx, nodes.index(f'{root}{suffix}'))

        # Capacitor
        for item in comp_lists['capacitor']:
            root = item['internal_root']
            root_idx = nodes.index(root)
            for suffix in ['_P', '_N']:
                set_conn(root_idx, nodes.index(f'{root}{suffix}'))

        # Inductor
        for item in comp_lists['inductor']:
            root = item['internal_root']
            root_idx = nodes.index(root)
            for suffix in ['_P', '_N']:
                set_conn(root_idx, nodes.index(f'{root}{suffix}'))

        # Diode
        for item in comp_lists['diode']:
            root = item['internal_root']
            root_idx = nodes.index(root)
            for suffix in ['_P', '_N']:
                set_conn(root_idx, nodes.index(f'{root}{suffix}'))

        # XOR
        for item in comp_lists['XOR']:
            root = item['internal_root']
            root_idx = nodes.index(root)
            for suffix in ['_A', '_B', '_VDD', '_VSS', '_Y']:
                set_conn(root_idx, nodes.index(f'{root}{suffix}'))

        # PFD
        for item in comp_lists['PFD']:
            root = item['internal_root']
            root_idx = nodes.index(root)
            for suffix in ['_A', '_B', '_QA', '_QB', '_VDD', '_VSS']:
                set_conn(root_idx, nodes.index(f'{root}{suffix}'))

        # INVERTER
        for item in comp_lists['INVERTER']:
            root = item['internal_root']
            root_idx = nodes.index(root)
            for suffix in ['_A', '_Q', '_VDD', '_VSS']:
                set_conn(root_idx, nodes.index(f'{root}{suffix}'))

        # TRANSMISSION_GATE
        for item in comp_lists['TRANSMISSION_GATE']:
            root = item['internal_root']
            root_idx = nodes.index(root)
            for suffix in ['_A', '_B', '_C', '_VDD', '_VSS']:
                set_conn(root_idx, nodes.index(f'{root}{suffix}'))

        # Fill External Connections (Netlist Connectivity)
        self.reset_counters() 
        
        # We process the exact same sequence to ensure index matching
        for component in netlist_data:
            if not component: continue
            
            raw_type = component[-1]
            name = component[0]
            
            # Re-determine type (must match first pass logic)
            if raw_type in self.node_types:
                component_type = raw_type
                # Standard Format: Name N1 N2 ... Type
                # slice: [1:-1]
                element = component[1:-1]
            else:
                prefix = name[0].upper()
                if prefix in prefix_map:
                    component_type = prefix_map[prefix]
                    if prefix == 'Q' and '2N2907' in raw_type:
                         component_type = 'pnp'
                         
                    # Standard SPICE: Name N1 N2 ... Value/Model
                    # We need to grab nodes.
                    # R, C, L, D: 2 nodes usually (indices 1, 2)
                    # Q, M: 3 or 4 nodes
                    # We assume parsing splits: Name, n1, n2, ..., val
                    # so element = component[1:-1] might include '5V' if we aren't careful?
                    # Actually, read_netlist splits line. 
                    # "R1 2 3 1k" -> ['R1', '2', '3', '1k'] -> [1:-1] is ['2', '3']. Correct.
                    # "Q1 c b e model" -> ['Q1', 'c', 'b', 'e', 'model'] -> [1:-1] -> ['c', 'b', 'e']. Correct.
                    # "M1 d g s b model" -> ['M1', 'd', 'g', 's', 'b', 'model'] -> [1:-1] -> ['d', 'g', 's', 'b']. Correct.
                    element = component[1:-1]
                else:
                    # Skip unsupported (V, I, etc)
                    continue

            index = self.counters[component_type]
            self.counters[component_type] += 1
            
            connections = []
            if component_type == 'nmos4':
                connections = [f'NM{index}_D', f'NM{index}_G', f'NM{index}_S', f'NM{index}_B']
                # Standard SPICE might only have 3 nodes for MOSFET? If so, we need to handle. 
                # Assuming 4 for now to match 'nmos4'. If 3 provided, maybe replicate Source for Bulk?
                if len(element) == 3: element.append(element[2]) # S=B
            elif component_type == 'pmos4':
                connections = [f'PM{index}_D', f'PM{index}_G', f'PM{index}_S', f'PM{index}_B']
                if len(element) == 3: element.append(element[2])
            elif component_type == 'npn':
                connections = [f'NPN{index}_C', f'NPN{index}_B', f'NPN{index}_E']
            elif component_type == 'pnp':
                connections = [f'PNP{index}_C', f'PNP{index}_B', f'PNP{index}_E']
            elif component_type == 'resistor':
                connections = [f'R{index}_P', f'R{index}_N']
            elif component_type == 'capacitor':
                connections = [f'C{index}_P', f'C{index}_N']
            elif component_type == 'inductor':
                connections = [f'L{index}_P', f'L{index}_N']
            elif component_type == 'diode':
                connections = [f'DIO{index}_P', f'DIO{index}_N']
            elif component_type == 'XOR':
                connections = [f'XOR{index}_A', f'XOR{index}_B', f'XOR{index}_VDD', f'XOR{index}_VSS', f'XOR{index}_Y']
            elif component_type == 'PFD':
                connections = [f'PFD{index}_A', f'PFD{index}_B', f'PFD{index}_QA', f'PFD{index}_QB', f'PFD{index}_VDD', f'PFD{index}_VSS']
            elif component_type == 'INVERTER':
                connections = [f'INVERTER{index}_A', f'INVERTER{index}_Q', f'INVERTER{index}_VDD', f'INVERTER{index}_VSS']
            elif component_type == 'TRANSMISSION_GATE':
                connections = [f'TRANSMISSION_GATE{index}_A', f'TRANSMISSION_GATE{index}_B', f'TRANSMISSION_GATE{index}_C', f'TRANSMISSION_GATE{index}_VDD', f'TRANSMISSION_GATE{index}_VSS']
            
            # Map component terminals to netlist nodes
            # Note: element might be shorter/longer than connections if models mismatch
            # We zip to the shorter length
            for conn, el in zip(connections, element):
                if el in nodes:
                    matrix.at[conn, el] = 1
                    matrix.at[el, conn] = 1
                    if el in ports[:]:
                        node_connection.append((conn, el))
                else:
                    net_connections.append((conn, el))

        # Create a dictionary to store net to nodes mapping
        net_dict = {}
        for conn, net in net_connections:
            if net not in net_dict:
                net_dict[net] = []
            net_dict[net].append(conn)

        # Fill the matrix with indirect connections based on net sharing
        for net, conn_list in net_dict.items():
            for i in range(len(conn_list)):
                for j in range(i + 1, len(conn_list)):
                    matrix.at[conn_list[i], conn_list[j]] = 1
                    matrix.at[conn_list[j], conn_list[i]] = 1

        # Handle port connections logic from original script
        connection_map = {}
        # Iterate over the list of pairs
        for first, second in node_connection:
            if second not in connection_map:
                connection_map[second] = []
            connection_map[second].append(first)
        
        # Find new connections where multiple elements share the same second element
        port_connections = []
        for second, elements in connection_map.items():
            if len(elements) > 1:
                for i in range(len(elements)):
                    for j in range(i + 1, len(elements)):
                        port_connections.append((elements[i], elements[j]))

        # Fill the matrix with indirect connections based on net sharing (Ports)
        for net, conn_list in port_connections:
            # Note: original used matrix.at[net, conn_list] which might be valid if they are single strings, 
            # but here 'port_connections' yields pairs (u, v).
            # The original code:
            # for net, conn_list in port_connections:
            #     matrix.at[net, conn_list] = 1  <-- this looks like a bug in original if conn_list is a string?
            #     matrix.at[conn_list, net] = 1
            # In original: port_connections.append((elements[i], elements[j])) -> So 'net' is elements[i], 'conn_list' is elements[j]
            matrix.at[net, conn_list] = 1
            matrix.at[conn_list, net] = 1
            
        return nodes, matrix

if __name__ == "__main__":
    # Example Usage
    tokenizer = AnalogGenieTokenizer()
    
    # Simple Example Netlist
    # Represents: 
    # M1 2 1 0 0 nmos4 -> NM1 (D=2, G=1, S=0, B=0)
    # R1 2 3 resistor  -> R1 (P=2, N=3)
    
    example_netlist_lines = [
        "VIN 1 0 DC 24",
        "R6 1 2 1k",
        "D1 2 0 D1N4730", # 3.9V Zener Diode
        "XU1 2 6 1 0 3 LM741C",
        "Q1 1 3 4 TIP41",
        "Q2 3 7 5 2N2222",
        "R1 4 7 1k",
        "R2 7 0 22k",
        "R3 4 5 10",
        "R4a 5 6 5k", # Potentiometer R4 top half
        "R4b 6 8 5k", # Potentiometer R4 bottom half
        "R5 8 0 3.3k",
        "C1 5 0 10u"
    ]
    
    # Pre-process lines as per read_netlist
    parsed_netlist = []
    for line in example_netlist_lines:
        parts = line.split(';')[0].strip().replace('(', '').replace(')', '').split() # Handling comments if any
        parsed_netlist.append(parts)
        
    example_ports = ['1', '0'] # Arbitrary ports for context
    
    print("Processing User Netlist...")
    # print(f"Netlist: {example_netlist_lines}")
    
    nodes, matrix = tokenizer.tokenize(parsed_netlist, example_ports)
    
    print(f"\nGenerated Tokens ({len(nodes)}):")
    print(nodes)
    
    print(f"\nAdjacency Matrix Shape: {matrix.shape}")
    print("Matrix Head:")
    print(matrix.head())
    
    # Save to CSV for inspection if needed
    # matrix.to_csv("example_graph.csv")
