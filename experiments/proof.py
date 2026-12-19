"""Produce the noiseless decision certificate and verify it in an isolated interpreter."""
from pathlib import Path
import subprocess
import sys

from axiom.auditing.active import certify
from axiom.auditing.mapping import mapping_certificate
from axiom.runtime import ROOT
from experiments.evidence import read, write, provenance


def prove(output):
    output.mkdir(exist_ok=False, parents=True)
    check = output / "independent.json"
    result = certify()
    subprocess.run([sys.executable, "-I", "-S", str(ROOT / "scripts/check_theorem.py"),
                    "--output", str(check.resolve())], check=True, timeout=300)
    second = read(check)
    expected = [r["denominator"] - r["optimal_correct"] for r in result["horizons"][:6]]
    if (second["root_errors_0_to_5"] != expected
            or second["all_horizon_root_coefficients"] != result["induction"]["root_coefficients"]
            or second["policy_states"] != result["induction"]["policy_states"]
            or second["minimum_menu"] != result["shared_policy_lower_bound"]["minimum"]):
        raise RuntimeError("independent analyses disagree")
    result["second_checker_agrees"] = True
    result["one_symbol_problem"] = mapping_certificate()
    result["environment"] = provenance(["scripts/check_theorem.py", "axiom/auditing/active.py",
                                       "axiom/compiler/active.py", "axiom/compiler/probes.py",
                                       "axiom/compiler/__init__.py", "axiom/auditing/mapping.py",
                                       "axiom/router/mapping.py", "experiments/proof.py"])
    write(output / "certificate.json", result)
    print(result["induction"])


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    prove(parser.parse_args().output)
