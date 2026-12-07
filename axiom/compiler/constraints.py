"""Finite CNF constraints and Horn forward-chaining over threshold graphs."""
from itertools import product
import numpy as np
from axiom.compiler import Builder

MAX_VARIABLES = 10
MAX_CLAUSES = 32


def compile_cnf(variables, clauses):
    """Each literal is a signed one-based variable number. Empty clauses are false."""
    clauses = tuple(tuple(clause) for clause in clauses)
    if not 1 <= variables <= MAX_VARIABLES or len(clauses) > MAX_CLAUSES:
        raise ValueError("CNF exceeds the declared compiler domain")
    if any(len(clause) > MAX_VARIABLES or any(type(lit) is not int or not 1 <= abs(lit) <= variables
                                             for lit in clause) for clause in clauses):
        raise ValueError("invalid bounded CNF literal")
    builder = Builder(variables)
    conjunction = builder.one
    for clause in clauses:
        disjunction = builder.zero
        for lit in clause:
            signal = lit - 1 if lit > 0 else builder.gate("not", -lit - 1)
            disjunction = builder.gate("or", disjunction, signal)
        conjunction = builder.gate("and", conjunction, disjunction)
    return builder.build("bounded CNF", (conjunction,), 1)


def satisfying_assignment(circuit):
    """Independent bounded binary search across the compiled predicate's finite input space."""
    if circuit.inputs > MAX_VARIABLES or len(circuit.output) != 1:
        raise ValueError("require a bounded scalar predicate")
    candidates = np.asarray(list(product((0, 1), repeat=circuit.inputs)), dtype=np.uint8)
    solutions = np.flatnonzero(circuit(candidates, "int8")[:, 0])
    return tuple(int(x) for x in candidates[solutions[0]]) if len(solutions) else None


def compile_horn(variables, rules):
    """Propagate Boolean facts through fixed Horn rules to a bounded least fixed point."""
    rules = tuple((tuple(premises), target) for premises, target in rules)
    if not 1 <= variables <= MAX_VARIABLES or len(rules) > MAX_CLAUSES:
        raise ValueError("Horn program exceeds the declared compiler domain")
    if any(len(premises) > MAX_VARIABLES or any(type(x) is not int or not 0 <= x < variables
                                              for x in (*premises, target)) for premises, target in rules):
        raise ValueError("invalid Horn atom index")
    builder = Builder(variables)
    state = list(range(variables))
    for _ in range(variables):
        next_state = state.copy()
        for premises, target in rules:
            fire = builder.one
            for atom in premises:
                fire = builder.gate("and", fire, state[atom])
            next_state[target] = builder.gate("or", next_state[target], fire)
        state = next_state
    return builder.build("bounded Horn closure", state, variables)
