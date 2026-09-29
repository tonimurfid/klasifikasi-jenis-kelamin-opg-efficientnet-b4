"""Synthetic small MBConv illustration; NOT an EfficientNet training implementation.

Pure-Python reverse-mode differentiation and independent central differences.
No dataset access, external dependencies, random draws, or source-image changes.
"""
import argparse
import json
import math
from pathlib import Path


class Scalar:
    def __init__(self, value, parents=()):
        self.value = float(value)
        self.parents = parents
        self.grad = 0.0

    def __add__(self, other):
        other = as_scalar(other)
        return Scalar(self.value + other.value, ((self, 1.0), (other, 1.0)))

    __radd__ = __add__

    def __mul__(self, other):
        other = as_scalar(other)
        return Scalar(self.value * other.value,
                      ((self, other.value), (other, self.value)))

    __rmul__ = __mul__

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + -as_scalar(other)

    def __truediv__(self, other):
        return self * as_scalar(other) ** -1

    def __pow__(self, power):
        return Scalar(self.value ** power,
                      ((self, power * self.value ** (power - 1)),))

    def exp(self):
        value = math.exp(self.value)
        return Scalar(value, ((self, value),))

    def log(self):
        return Scalar(math.log(self.value), ((self, 1 / self.value),))

    def backward(self):
        order, seen = [], set()

        def visit(node):
            if id(node) in seen:
                return
            seen.add(id(node))
            for parent, _ in node.parents:
                visit(parent)
            order.append(node)

        visit(self)
        for node in order:
            node.grad = 0.0
        self.grad = 1.0
        for node in reversed(order):
            for parent, derivative in node.parents:
                parent.grad += node.grad * derivative


def as_scalar(x):
    return x if isinstance(x, Scalar) else Scalar(x)


def sigmoid(x):
    return (1 + (-x).exp()) ** -1


def silu(x):
    return x * sigmoid(x)


def flatten(x):
    if isinstance(x, list):
        return [n for row in x for n in flatten(row)]
    return [x]


def unpack(x, attr='value'):
    if isinstance(x, list):
        return [unpack(row, attr) for row in x]
    return getattr(x, attr)


def run(overrides=None, backward=True, return_nodes=False):
    overrides = overrides or {}
    leaves, params, trace, stats = {}, {}, {}, {}

    def parameter(name, value):
        node = Scalar(overrides.get(name, value))
        params[name] = leaves[name] = node
        return node

    x = []
    for c in range(3):
        plane = []
        for r in range(4):
            row = []
            for s in range(4):
                name = f'input.{c}.{r}.{s}'
                node = Scalar(overrides.get(name, (4*r+s+1)/10))
                leaves[name] = node
                row.append(node)
            plane.append(row)
        x.append(plane)
    trace['input'] = x

    def conv(a, kernel, stride=1, padding=0):
        channels, height, width = len(a), len(a[0]), len(a[0][0])
        size = len(kernel[0])
        oh = (height + 2*padding - size)//stride + 1
        ow = (width + 2*padding - size)//stride + 1
        result = []
        for r in range(oh):
            row = []
            for s in range(ow):
                value = Scalar(0)
                for c in range(channels):
                    for i in range(size):
                        for j in range(size):
                            ri, sj = r*stride+i-padding, s*stride+j-padding
                            if 0 <= ri < height and 0 <= sj < width:
                                value += kernel[c][i][j]*a[c][ri][sj]
                row.append(value)
            result.append(row)
        return result

    def bn(name, planes, beta_defaults=None):
        result = []
        stats[name] = []
        for c, plane in enumerate(planes):
            values = flatten(plane)
            mean = sum(values)/len(values)
            variance = sum((a-mean)**2 for a in values)/len(values)
            gamma = parameter(f'{name}.gamma.{c}', 1)
            beta = parameter(f'{name}.beta.{c}',
                             beta_defaults[c] if beta_defaults else 0)
            inv = (variance+1e-5)**-.5
            result.append([[gamma*(a-mean)*inv+beta for a in row] for row in plane])
            stats[name].append({'mean':mean.value, 'variance':variance.value})
        return result

    def activate(planes):
        return [[[silu(a) for a in row] for row in plane] for plane in planes]

    stem_k = [[[parameter(f'stem.{c}.{i}.{j}', 1/30)
                for j in range(3)] for i in range(3)] for c in range(3)]
    trace['stem_raw'] = [conv(x, stem_k, stride=2, padding=1)]
    trace['stem_bn'] = bn('bn_stem', trace['stem_raw'])
    b = trace['B'] = activate(trace['stem_bn'])
    expansion = [parameter('expand.0', .8), parameter('expand.1', 1.2)]
    trace['expand_raw'] = [[[e*a for a in row] for row in b[0]] for e in expansion]
    trace['expand_bn'] = bn('bn_expand', trace['expand_raw'])
    e = trace['E'] = activate(trace['expand_bn'])
    kernels = [[[0,.1,0],[.1,.6,.1],[0,.1,0]],
               [[0,-.1,0],[.2,.5,.1],[0,0,.1]]]
    dw_k = [[[parameter(f'depthwise.{c}.{i}.{j}', kernels[c][i][j])
              for j in range(3)] for i in range(3)] for c in range(2)]
    trace['depthwise_raw'] = [conv([e[c]], [dw_k[c]], padding=1) for c in range(2)]
    trace['depthwise_bn'] = bn('bn_depthwise', trace['depthwise_raw'])
    d = trace['D'] = activate(trace['depthwise_bn'])
    sq = trace['squeeze'] = [sum(flatten(plane))/4 for plane in d]
    red_w = [parameter('se_reduce.0', .4), parameter('se_reduce.1', -.2)]
    red_b = parameter('se_reduce.bias', .1)
    red = trace['se_reduce_raw'] = sum(w*a for w,a in zip(red_w,sq))+red_b
    red_act = trace['se_reduce_act'] = silu(red)
    se_w = [parameter('se_expand.0', .5), parameter('se_expand.1', -.3)]
    se_b = [parameter('se_expand.bias.0', .05), parameter('se_expand.bias.1', -.05)]
    se_z = trace['se_logits'] = [w*red_act+bias for w,bias in zip(se_w,se_b)]
    gates = trace['gates'] = [sigmoid(a) for a in se_z]
    t = trace['T'] = [[[gates[c]*a for a in row] for row in d[c]] for c in range(2)]
    proj = [parameter('project.0', .7), parameter('project.1', -.4)]
    trace['project_raw'] = [[[sum(proj[c]*t[c][r][s] for c in range(2))
                             for s in range(2)] for r in range(2)]]
    q = trace['Q'] = bn('bn_project', trace['project_raw'])
    trace['scaled_branch'] = [[[a/.8 for a in row] for row in q[0]]]
    residual = trace['R'] = [[[b[0][r][s]+q[0][r][s]/.8
                              for s in range(2)] for r in range(2)]]
    final_w = [parameter('final.0', .9), parameter('final.1', -.6)]
    trace['final_raw'] = [[[w*a for a in row] for row in residual[0]] for w in final_w]
    trace['final_bn'] = bn('bn_final', trace['final_raw'], [.1,-.1])
    features = trace['A'] = activate(trace['final_bn'])
    h = trace['h'] = [sum(flatten(plane))/4 for plane in features]
    dropped = trace['h_drop'] = [h[0]/.6, h[1]*0]
    head_w = [parameter('head.0', .8), parameter('head.1', -.5)]
    head_b = parameter('head.bias', .1)
    z = trace['z'] = sum(w*a for w,a in zip(head_w,dropped))+head_b
    prob = trace['p'] = sigmoid(z)
    loss = trace['loss'] = -prob.log()
    if backward:
        loss.backward()
    cam_raw = [[sum(head_w[c].value/4*features[c][r][s].value for c in range(2))
                for s in range(2)] for r in range(2)]
    cam = [[max(0,a) for a in row] for row in cam_raw]
    eval_z = sum(head_w[c].value*h[c].value for c in range(2))+head_b.value
    result = {'trace': {key:unpack(value) for key,value in trace.items()},
            'trace_grads': {key:unpack(value,'grad') for key,value in trace.items()},
            'bn_stats': stats,
            'parameters': {key:value.value for key,value in params.items()},
            'parameter_grads': {key:value.grad for key,value in params.items()},
            'leaves': {key:value.value for key,value in leaves.items()},
            'leaf_grads': {key:value.grad for key,value in leaves.items()},
            'gradcam': {'local_inference_logit':eval_z, 'raw':cam_raw, 'relu':cam},
            'adam_stem_center': params['stem.0.1.1'].value-
            1e-4*params['stem.0.1.1'].grad/(abs(params['stem.0.1.1'].grad)+1e-8)}
    if return_nodes:
        # Used only by the formula-workbook builder; default JSON stays numeric.
        result['_node_references'] = {'trace': trace, 'params': params, 'leaves': leaves}
    return result


def verify(result):
    errors = []
    step = 1e-6
    for key, value in result['leaves'].items():
        plus = run({key:value+step}, backward=False)['trace']['loss']
        minus = run({key:value-step}, backward=False)['trace']['loss']
        numeric = (plus-minus)/(2*step)
        analytic = result['leaf_grads'][key]
        error = abs(numeric-analytic)
        assert error < 2e-6 + 2e-5*abs(numeric), (key,numeric,analytic,error)
        errors.append(error)
    assert result['trace_grads']['h'][1] == 0
    assert result['parameter_grads']['head.1'] == 0
    assert abs(result['parameter_grads']['stem.0.1.1']) > 1e-7
    assert all(math.isfinite(x) for x in result['leaf_grads'].values())
    # Closed-form BN, SE, and residual derivatives independently check the trace.
    locations = [('bn_stem','stem_raw','stem_bn'),
                 ('bn_expand','expand_raw','expand_bn'),
                 ('bn_depthwise','depthwise_raw','depthwise_bn'),
                 ('bn_project','project_raw','Q'),
                 ('bn_final','final_raw','final_bn')]
    for bn_name, before, after in locations:
        for c, plane in enumerate(result['trace'][before]):
            xs = flatten(plane)
            ds = flatten(result['trace_grads'][after][c])
            mu = result['bn_stats'][bn_name][c]['mean']
            var = result['bn_stats'][bn_name][c]['variance']
            gamma = result['parameters'][f'{bn_name}.gamma.{c}']
            xhat = [(x-mu)/math.sqrt(var+1e-5) for x in xs]
            expected = [gamma/(4*math.sqrt(var+1e-5)) *
                        (4*d-sum(ds)-xh*sum(a*b for a,b in zip(ds,xhat)))
                        for d,xh in zip(ds,xhat)]
            actual = flatten(result['trace_grads'][before][c])
            assert max(abs(a-b) for a,b in zip(expected,actual)) < 1e-12
    for c in range(2):
        for j,(dt,dd) in enumerate(zip(flatten(result['trace_grads']['T'][c]),
                                     flatten(result['trace_grads']['D'][c]))):
            expected = result['trace']['gates'][c]*dt + result['trace_grads']['squeeze'][c]/4
            assert abs(expected-dd) < 1e-12
    for j,db in enumerate(flatten(result['trace_grads']['B'][0])):
        expected = flatten(result['trace_grads']['R'][0])[j]
        expected += .8*flatten(result['trace_grads']['expand_raw'][0])[j]
        expected += 1.2*flatten(result['trace_grads']['expand_raw'][1])[j]
        assert abs(expected-db) < 1e-12
    cam_nodes = [[Scalar(v) for v in flatten(plane)] for plane in result['trace']['A']]
    score = sum(w*sum(plane)/4 for w,plane in zip([.8,-.5],cam_nodes))+.1
    score.backward()
    assert all(abs(n.grad-w/4)<1e-12 for w,plane in zip([.8,-.5],cam_nodes) for n in plane)
    return {'status':'PASS', 'leaf_gradients_checked':len(errors),
            'max_absolute_gradient_error':max(errors),
            'method':'reverse-mode differentiation vs central differences; fixed masks',
            'closed_form_checks':['training BN','SE dual path','residual dual path','local Grad-CAM score'],
            'synthetic_only':True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--output', type=Path, help='Write generated numeric trace JSON to this path')
    args = parser.parse_args()
    result = run()
    if args.verify:
        result['verification'] = verify(result)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2)+'\n')
        print(json.dumps({'output':str(args.output), 'verification':result.get('verification')},indent=2))
    else:
        print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
