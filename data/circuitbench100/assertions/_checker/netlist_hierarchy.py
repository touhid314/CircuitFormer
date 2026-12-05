"""Structural SPICE scope handling; no model or parameter simulation."""
import re


class NetlistError(ValueError):
    pass


def pin_indices(device, declarations):
    args = device.raw.split()[1:]
    kind = device.dtype
    if kind == 'K':
        return []
    if kind in 'MQJZST':
        count = 4 if kind in 'MST' else 3
        if kind == 'Q' and len(args) > 4 and args[4] in declarations:
            count = 4
        return list(range(count))
    if kind in 'EG':
        poly = re.fullmatch(r'POLY\((\d+)\)', args[2])
        return ([0, 1] + list(range(3, 3 + 2 * int(poly[1])))
                if poly else list(range(4)))
    return [0, 1]


def expand(lines, parse_flat, model_types, make_device):
    """Expand X instances with lexical definitions, private nodes and names.

    If no top-level devices exist, one unreferenced definition is accepted as
    the requested reusable circuit. Multiple unrelated roots are ambiguous.
    """
    root = {'name': '<ROOT>', 'ports': [], 'lines': [], 'defs': {}, 'parent': None}
    scope = root
    globals_ = {'0'}
    in_control = False
    for original in lines:
        tokens = original.upper().split()
        if not tokens:
            continue
        command = tokens[0]
        if command == '.CONTROL':
            in_control = True
            continue
        if command == '.ENDC':
            in_control = False
            continue
        if in_control:
            continue
        if command in ('.IF', '.ELSEIF', '.ELSE', '.ENDIF', '.FOR', '.ENDFOR', '.WHILE', '.ENDW'):
            raise NetlistError('unsupported topology-generating directive ' + command)
        if command == '.SUBCKT':
            if len(tokens) < 2 or tokens[1] in scope['defs']:
                raise NetlistError('missing or duplicate subcircuit name')
            ports = []
            for token in tokens[2:]:
                if '=' in token or token == 'PARAMS:':
                    break
                ports.append(token)
            if len(ports) != len(set(ports)):
                raise NetlistError('duplicate subcircuit port')
            child = {'name': tokens[1], 'ports': ports, 'lines': [],
                     'defs': {}, 'parent': scope}
            scope['defs'][child['name']] = child
            scope = child
        elif command == '.ENDS':
            if scope is root or (len(tokens) > 1 and tokens[1] != scope['name']):
                raise NetlistError('unmatched .ENDS')
            scope = scope['parent']
        elif command == '.END':
            if scope is not root:
                raise NetlistError('.END inside subcircuit')
            break
        elif command == '.GLOBAL':
            globals_.update(tokens[1:])
        else:
            scope['lines'].append(original)
    if scope is not root:
        raise NetlistError('unterminated subcircuit ' + scope['name'])

    def declarations(s):
        result = declarations(s['parent']) if s['parent'] else {}
        result.update(model_types(s['lines']))
        return result

    def instance(line):
        words = line.upper().split()
        if not words or not words[0].startswith('X'):
            return None
        positional = []
        for word in words[1:]:
            if '=' in word or word == 'PARAMS:':
                break
            positional.append(word)
        if not positional:
            raise NetlistError('missing subcircuit target: ' + words[0])
        return words[0], positional[:-1], positional[-1]

    def lookup(s, name):
        while s:
            if name in s['defs']:
                return s['defs'][name]
            s = s['parent']
        raise NetlistError('undefined subcircuit ' + name)

    def contents(s):
        models = declarations(s)
        devices = parse_flat(s['lines'], models)
        instances = [x for line in s['lines'] if (x := instance(line))]
        names = [d.name for d in devices] + [x[0] for x in instances]
        if len(names) != len(set(names)):
            raise NetlistError('duplicate device instance in scope ' + s['name'])
        return devices, instances, models

    output = []

    def visit(s, prefix, ports, active):
        if id(s) in active or len(active) >= 64:
            raise NetlistError('recursive or excessively deep subcircuit ' + s['name'])
        active = active | {id(s)}
        devices, instances, models = contents(s)

        def net(name):
            if name in globals_:
                return name
            return ports.get(name, prefix + name)

        for device in devices:
            tokens = device.raw.split()
            tokens[0] = prefix + device.name
            for i in pin_indices(device, models):
                if i + 1 >= len(tokens):
                    raise NetlistError('incomplete terminals: ' + device.name)
                tokens[i + 1] = net(tokens[i + 1])
            if device.dtype in 'FH':
                tokens[3] = prefix + tokens[3]
            elif device.dtype == 'K':
                tokens[1:3] = [prefix + name for name in tokens[1:3]]
            output.append(make_device(tokens[0], device.dtype,
                                      [net(n) for n in device.nets], device.model,
                                      ' '.join(tokens), device.model_type))
            if len(output) > 100000:
                raise NetlistError('expanded circuit exceeds 100000 devices')
        for name, nodes, target in instances:
            definition = lookup(s, target)
            if len(nodes) != len(definition['ports']):
                raise NetlistError('subcircuit port count mismatch: ' + name)
            visit(definition, prefix + name + '::',
                  dict(zip(definition['ports'], map(net, nodes))), active)

    devices, instances, _ = contents(root)
    if not devices and not instances and root['defs']:
        referenced = set()
        for definition in root['defs'].values():
            for line in definition['lines']:
                inst = instance(line)
                if inst:
                    referenced.add(inst[2])
        choices = [s for name, s in root['defs'].items() if name not in referenced]
        if len(choices) != 1:
            raise NetlistError('ambiguous or recursive standalone subcircuits; provide a top-level X instance')
        definition = choices[0]
        visit(definition, definition['name'] + '::',
              {port: port for port in definition['ports']}, set())
    else:
        visit(root, '', {}, set())
    return output
