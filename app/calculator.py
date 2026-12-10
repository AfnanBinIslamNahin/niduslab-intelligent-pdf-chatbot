"""Step 15: deterministic, allowlisted arithmetic using retrieved book formulas."""
import math
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class CalculationError(ValueError):
    pass


# Each operation is allowed only if its corresponding formula was retrieved.
# Inputs are in the indicated order; vector inputs are lists.
OPERATIONS = {
    'house_price': ('house_price', 'area_m2, age_years'),
    'sigmoid': ('4.1.1', 'z'),
    'gradient_descent': ('2.3.1', 'old_weight, learning_rate, gradient'),
    'bayes': ('2.2.1', 'prior, likelihood, evidence_probability'),
    'bayes_binary': ('2.2.1', 'prior, sensitivity, false_positive_rate'),
    'linear_prediction': ('3.1.1', 'intercept, weight, feature'),
    'classification_metrics': ('classification_metrics', 'TP, FP, FN, TN'),
    'classification_prf': ('classification_metrics', 'TP, FP, FN'),
    'knn_vote': ('knn_vote', 'votes_for_class, k'),
    'relu': ('relu', 'z'),
    'odds': ('odds', 'probability'),
    'dot_product': ('dot_product', '[all a values], [all b values]'),
    'expected_value': ('expected_value', '[outcomes], [probabilities]'),
    'variance': ('variance', '[outcomes], [probabilities]'),
    'residual_mse': ('residual_mse', '[actual values], [predicted values]'),
    'rmse_mae': ('rmse_mae', '[residuals]'),
}


class CalculationPlan(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    status: Literal['ready', 'missing_inputs', 'unsupported']
    operation: str
    source_id: str
    # One list per argument; a scalar is represented by a one-element list.
    arguments: list[list[float]] = Field(max_length=10)


def f(x):
    return format(x, '.10g')


def require(condition, message):
    if not condition:
        raise CalculationError(message)


def probability(x):
    require(0 <= x <= 1, 'Probabilities must be between 0 and 1.')
    return x


def ratio(n, d):
    require(d != 0, 'The denominator is zero; this quantity is undefined.')
    return n / d


def scalar_args(args, count):
    require(len(args) == count and all(len(a) == 1 for a in args),
            'Incorrect number or shape of calculation inputs.')
    return [a[0] for a in args]


def pair(args):
    require(len(args) == 2 and len(args[0]) == len(args[1]),
            'Two equally sized nonempty vectors are required.')
    return args


def calculate(operation, args):
    require(operation in OPERATIONS, 'Unsupported calculation.')
    require(0 < len(args) <= 10 and all(0 < len(a) <= 1000 for a in args),
            'Invalid argument size.')
    require(all(math.isfinite(x) and abs(x) <= 1e12 for a in args for x in a),
            'Inputs must be finite and within the supported numerical range.')
    if operation == 'house_price':
        a, y = scalar_args(args, 2)
        require(a >= 0 and y >= 0, 'Area and age cannot be negative.')
        v = 40 + 2.1*a - 1.5*y
        return (f'Price (thousands of dollars) = 40 + 2.1 × area − 1.5 × age\n'
                f'= 40 + 2.1 × {f(a)} − 1.5 × {f(y)}\n'
                f'= {f(v)} thousand dollars\nPredicted price = ${v*1000:,.2f}')
    if operation == 'sigmoid':
        z, = scalar_args(args, 1)
        # Stable equivalent avoids exp overflow for very negative z.
        v = 1/(1+math.exp(-z)) if z >= 0 else math.exp(z)/(1+math.exp(z))
        return f'Sigmoid(z) = 1 / (1 + exp(−z))\n= 1 / (1 + exp(−({f(z)})))\n= {f(v)}'
    if operation == 'gradient_descent':
        w, lr, g = scalar_args(args, 3)
        require(lr >= 0, 'Learning rate cannot be negative.')
        return f'New weight = old weight − learning rate × gradient\n= {f(w)} − {f(lr)} × ({f(g)})\n= {f(w-lr*g)}'
    if operation in ('bayes', 'bayes_binary'):
        p, likelihood, third = map(probability, scalar_args(args, 3))
        if operation == 'bayes_binary':
            denominator = likelihood*p + third*(1-p)
            step = f'P(E) = {f(likelihood)} × {f(p)} + {f(third)} × (1 − {f(p)}) = {f(denominator)}\n'
        else:
            denominator = third
            step = ''
        v = ratio(likelihood*p, denominator)
        require(0 <= v <= 1+1e-12, 'Inconsistent probability inputs.')
        return step + f'P(H|E) = P(E|H) × P(H) / P(E)\n= {f(likelihood)} × {f(p)} / {f(denominator)}\n= {f(v)} ({v:.2%})'
    if operation == 'linear_prediction':
        b, w, x = scalar_args(args, 3)
        return f'Prediction = intercept + weight × feature\n= {f(b)} + {f(w)} × ({f(x)})\n= {f(b+w*x)}'

    if operation == 'classification_prf':
        tp, fp, fn = scalar_args(args, 3)

        require(
            all(x >= 0 and float(x).is_integer()
                for x in (tp, fp, fn)),
            'Counts must be nonnegative integers.'
        )

        metrics = [
            ('Precision', tp, tp + fp),
            ('Recall', tp, tp + fn),
            ('F1', 2 * tp, 2 * tp + fp + fn),
        ]

        return '\n'.join(
            f'{name} = {f(n)}/{f(d)} = {n/d:.2%}'
            if d else
            f'{name} = {f(n)}/{f(d)} (undefined)'
            for name, n, d in metrics
        )

    if operation == 'classification_metrics':
        tp, fp, fn, tn = scalar_args(args, 4)
        require(all(x >= 0 and x.is_integer() for x in (tp,fp,fn,tn)), 'Counts must be nonnegative integers.')
        metrics = [('Accuracy', tp+tn, tp+fp+fn+tn), ('Precision', tp, tp+fp),
                   ('Recall', tp, tp+fn), ('Specificity', tn, tn+fp),
                   ('F1', 2*tp, 2*tp+fp+fn)]
        return '\n'.join(f'{name} = {f(n)}/{f(d)} = {n/d:.2%}' if d else
                         f'{name} = {f(n)}/{f(d)} (undefined)' for name,n,d in metrics)
    if operation == 'knn_vote':
        votes, k = scalar_args(args, 2)
        require(votes.is_integer() and k.is_integer() and 0 <= votes <= k and k > 0, 'Invalid vote counts.')
        return f'Vote fraction = votes / k\n= {f(votes)} / {f(k)}\n= {votes/k:.2%}'
    if operation == 'relu':
        z, = scalar_args(args, 1)
        return f'ReLU(z) = max(0, z)\n= max(0, {f(z)})\n= {f(max(0,z))}'
    if operation == 'odds':
        p, = scalar_args(args, 1)
        probability(p)
        require(0 < p < 1, 'Finite odds and log-odds require 0 < p < 1.')
        odds = p/(1-p)
        return f'Odds = p/(1−p) = {f(p)}/(1−{f(p)}) = {f(odds)}\nLog-odds = ln({f(odds)}) = {f(math.log(odds))}'
    if operation == 'dot_product':
        a,b = pair(args)
        products = [x*y for x,y in zip(a,b)]
        return f'Dot product = sum of corresponding products\nProducts: {[f(x) for x in products]}\nSum = {f(math.fsum(products))}'
    if operation in ('expected_value','variance'):
        x,p = pair(args)
        require(all(0 <= a <= 1 for a in p) and math.isclose(math.fsum(p),1,abs_tol=1e-8), 'Probabilities must sum to one.')
        products = [a*b for a,b in zip(x,p)]
        mean = math.fsum(products)
        step = f'E[X] = sum(x × p)\nWeighted terms: {[f(a) for a in products]}\nE[X] = {f(mean)}'
        if operation == 'expected_value':
            return step
        terms = [(a-mean)**2*b for a,b in zip(x,p)]
        v = math.fsum(terms)
        return step + f'\nVariance = sum((x − E[X])² × p)\nWeighted squared deviations: {[f(a) for a in terms]}\nVariance = {f(v)}\nStandard deviation = {f(math.sqrt(v))}'
    if operation == 'residual_mse':
        actual,predicted = pair(args)
        residuals = [a-b for a,b in zip(actual,predicted)]
        mse = math.fsum(r*r for r in residuals)/len(residuals)
        return f'Residuals (actual − predicted): {[f(r) for r in residuals]}\nMSE = sum(residual²)/{len(residuals)} = {f(mse)}'
    if operation == 'rmse_mae':
        require(len(args) == 1, 'Provide a list of residuals.')
        r = args[0]
        mse = math.fsum(x*x for x in r)/len(r)
        mae = math.fsum(abs(x) for x in r)/len(r)
        return f'MSE = mean(residual²) = {f(mse)}\nRMSE = sqrt({f(mse)}) = {f(math.sqrt(mse))}\nMAE = mean(|residual|) = {f(mae)}'
    raise CalculationError('Unsupported calculation.')


def available_operations(chunks):
    return [{'operation': op, 'arguments_in_order': args, 'source_id': c['id'], 'text': c['text']}
            for op, (formula_id,args) in OPERATIONS.items() for c in chunks
            if c.get('kind') == 'formula' and c.get('parent_id') == 'formula_'+formula_id]


def execute_plan(plan, chunks):
    """Require a matching retrieved formula. Never execute model-supplied code."""
    require(plan.status == 'ready', 'Calculation plan is not ready.')
    matches = [x for x in available_operations(chunks)
               if x['operation'] == plan.operation and x['source_id'] == plan.source_id]
    require(len(matches) == 1, 'Calculation must use a matching retrieved formula.')
    result = calculate(plan.operation, plan.arguments)
    source = next(c for c in chunks if c['id'] == plan.source_id)
    return result, source
