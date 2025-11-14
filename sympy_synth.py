"""
SymPy-based synthetic dataset generator for symbolic reasoning tasks.
Generates JSONL with prompt, target, rule_label, and intermediate steps.
"""

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple
import sympy as sp
from sympy import symbols, expand, factor, simplify, diff
from sympy.parsing.sympy_parser import parse_expr


class SymbolicDataGenerator:
    """Generates synthetic symbolic reasoning datasets."""
    
    RULES = [
        "expand",
        "factor", 
        "simplify",
        "distribute",
        "differentiate_product",
        "differentiate_chain",
        "differentiate_quotient"
    ]
    
    def __init__(self, seed: int = 42):
        random.seed(seed)
        self.x, self.y, self.z = symbols('x y z')
        
    def generate_polynomial(self, degree: int = 3, max_coef: int = 5) -> sp.Expr:
        """Generate random polynomial."""
        coefs = [random.randint(-max_coef, max_coef) for _ in range(degree + 1)]
        poly = sum(c * self.x**i for i, c in enumerate(coefs) if c != 0)
        return poly if poly != 0 else self.x
    
    def generate_expand_example(self) -> Dict:
        """Generate expansion example: (a+b)(c+d) -> ac + ad + bc + bd"""
        # Create factored form
        a = random.randint(1, 5)
        b = random.randint(-5, 5)
        c = random.randint(1, 5)
        d = random.randint(-5, 5)
        
        expr = (a*self.x + b) * (c*self.x + d)
        expanded = expand(expr)
        
        steps = [
            f"Original: {expr}",
            f"Apply distributive property",
            f"Result: {expanded}"
        ]
        
        return {
            "prompt": f"Expand the expression: {expr}",
            "target": str(expanded),
            "rule_label": "expand",
            "intermediate_steps": steps
        }
    
    def generate_factor_example(self) -> Dict:
        """Generate factoring example."""
        # Start with factored form, expand it, then ask to factor
        a = random.randint(1, 4)
        b = random.randint(-4, 4)
        c = random.randint(1, 4)
        
        factored = (a*self.x + b) * (c*self.x + b)
        expanded = expand(factored)
        result = factor(expanded)
        
        steps = [
            f"Original: {expanded}",
            f"Find common factors",
            f"Result: {result}"
        ]
        
        return {
            "prompt": f"Factor the expression: {expanded}",
            "target": str(result),
            "rule_label": "factor",
            "intermediate_steps": steps
        }
    
    def generate_simplify_example(self) -> Dict:
        """Generate simplification example."""
        # Create unnecessarily complex expression
        expr = (self.x**2 - 1) / (self.x - 1) if random.random() > 0.5 else \
               (self.x**2 + 2*self.x + 1) / (self.x + 1)
        
        simplified = simplify(expr)
        
        steps = [
            f"Original: {expr}",
            f"Cancel common factors",
            f"Result: {simplified}"
        ]
        
        return {
            "prompt": f"Simplify the expression: {expr}",
            "target": str(simplified),
            "rule_label": "simplify",
            "intermediate_steps": steps
        }
    
    def generate_distribute_example(self) -> Dict:
        """Generate distribution example: a(b+c) -> ab + ac"""
        a = random.randint(2, 5)
        b = random.randint(1, 5)
        c = random.randint(-5, 5)
        
        expr = a * (self.x**2 + b*self.x + c)
        distributed = expand(expr)
        
        steps = [
            f"Original: {expr}",
            f"Distribute {a} across terms",
            f"Result: {distributed}"
        ]
        
        return {
            "prompt": f"Distribute and expand: {expr}",
            "target": str(distributed),
            "rule_label": "distribute",
            "intermediate_steps": steps
        }
    
    def generate_differentiate_product_example(self) -> Dict:
        """Generate product rule differentiation."""
        # f(x) * g(x)
        f = self.x**random.randint(2, 4)
        g = sp.sin(self.x) if random.random() > 0.5 else sp.exp(self.x)
        
        expr = f * g
        derivative = diff(expr, self.x)
        
        steps = [
            f"Original: d/dx[{expr}]",
            f"Apply product rule: (f*g)' = f'*g + f*g'",
            f"Result: {derivative}"
        ]
        
        return {
            "prompt": f"Differentiate using product rule: {expr}",
            "target": str(derivative),
            "rule_label": "differentiate_product",
            "intermediate_steps": steps
        }
    
    def generate_differentiate_chain_example(self) -> Dict:
        """Generate chain rule differentiation."""
        # f(g(x))
        inner = self.x**2 + random.randint(1, 3)
        outer = sp.sin if random.random() > 0.5 else sp.cos
        
        expr = outer(inner)
        derivative = diff(expr, self.x)
        
        steps = [
            f"Original: d/dx[{expr}]",
            f"Apply chain rule: d/dx[f(g(x))] = f'(g(x)) * g'(x)",
            f"Result: {derivative}"
        ]
        
        return {
            "prompt": f"Differentiate using chain rule: {expr}",
            "target": str(derivative),
            "rule_label": "differentiate_chain",
            "intermediate_steps": steps
        }
    
    def generate_differentiate_quotient_example(self) -> Dict:
        """Generate quotient rule differentiation."""
        numerator = self.x**random.randint(2, 3)
        denominator = self.x + random.randint(1, 3)
        
        expr = numerator / denominator
        derivative = diff(expr, self.x)
        
        steps = [
            f"Original: d/dx[{expr}]",
            f"Apply quotient rule: (f/g)' = (f'*g - f*g')/g^2",
            f"Result: {derivative}"
        ]
        
        return {
            "prompt": f"Differentiate using quotient rule: {expr}",
            "target": str(derivative),
            "rule_label": "differentiate_quotient",
            "intermediate_steps": steps
        }
    
    def generate_example(self, rule: str = None) -> Dict:
        """Generate a single example for specified or random rule."""
        if rule is None:
            rule = random.choice(self.RULES)
        
        generators = {
            "expand": self.generate_expand_example,
            "factor": self.generate_factor_example,
            "simplify": self.generate_simplify_example,
            "distribute": self.generate_distribute_example,
            "differentiate_product": self.generate_differentiate_product_example,
            "differentiate_chain": self.generate_differentiate_chain_example,
            "differentiate_quotient": self.generate_differentiate_quotient_example
        }
        
        return generators[rule]()
    
    def generate_dataset(self, n_samples: int, output_path: str):
        """Generate full dataset and save to JSONL."""
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        # Balance examples across rules
        samples_per_rule = n_samples // len(self.RULES)
        extra = n_samples % len(self.RULES)
        
        examples = []
        for i, rule in enumerate(self.RULES):
            n = samples_per_rule + (1 if i < extra else 0)
            for _ in range(n):
                try:
                    example = self.generate_example(rule)
                    examples.append(example)
                except Exception as e:
                    print(f"Error generating {rule} example: {e}")
                    continue
        
        # Shuffle
        random.shuffle(examples)
        
        # Write JSONL
        with open(output_path, 'w') as f:
            for example in examples:
                f.write(json.dumps(example) + '\n')
        
        print(f"Generated {len(examples)} examples")
        print(f"Saved to {output_path}")
        
        # Print statistics
        rule_counts = {}
        for ex in examples:
            rule = ex['rule_label']
            rule_counts[rule] = rule_counts.get(rule, 0) + 1
        
        print("\nRule distribution:")
        for rule, count in sorted(rule_counts.items()):
            print(f"  {rule}: {count}")


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic symbolic reasoning dataset")
    parser.add_argument("--n", type=int, default=10000, help="Number of samples")
    parser.add_argument("--out", type=str, default="data/synth.jsonl", help="Output path")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    
    args = parser.parse_args()
    
    generator = SymbolicDataGenerator(seed=args.seed)
    generator.generate_dataset(args.n, args.out)


if __name__ == "__main__":
    main()
