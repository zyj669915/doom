"""Join exact MaleCNS labels to bodyIds and measured physical synapse counts."""
import argparse
from pathlib import Path
import json

import numpy as np
from scipy.sparse import csr_matrix
from flycns.compiled import read_compiled


GRAPH = Path('/root/doom/diagnostics/2026-12-01-full-vision-r5/compiled')
NAMES = ('DNa01','DNa02','DNg13','DNp20','DNp09','DNg100','DopaMeander','DNa03','MDN',
         'LC10a','AOTU019','AOTU025','DNpe017','MN9')
MOTOR = ('DNa01','DNa02','DNg13','DNp20','DNp09','DNg100','DNa03','MDN','DNpe017','MN9')
VISUAL = ('LC10a','AOTU019','AOTU025')
SHAM = ('LC4','LC6','LC9','LC10b','LC10c-1','LC10d','LC10e','LC11','LC12','LC15','AOTU016','AOTU018','AOTU022')


def save(path,payload):
    path.write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n')


class Map:
    def __init__(self, graph):
        self.graph = graph
        self.body = graph['neuron_body_id']
        self.typ = np.asarray(graph.strings['type'])[graph['neuron_type']]
        self.sup = np.asarray(graph.strings['superclass'])[graph['neuron_superclass']]
        self.class_ = np.asarray(graph.strings['class'])[graph['neuron_class']]
        self.side = np.asarray(graph.strings['side'])[graph['neuron_side']]
        self.nt = np.asarray(graph.strings['transmitter'])[graph['neuron_nt']]
        self.sign = graph['neuron_sign']
        self.adj = csr_matrix((graph['csr_count'],graph['csr_indices'],graph['csr_indptr']),shape=(graph.n_neurons,graph.n_neurons))
        self.upstream = self.adj.tocsc()
        self.groups = {name:np.flatnonzero(self.typ==name) for name in NAMES+SHAM}
        for dn in ('DNp09','DNg100'):
            units = self.groups[dn]
            if len(units)==0:
                continue
            score = np.asarray(self.adj[units].sum(axis=0)).ravel()
            for kind in ('vnc_intrinsic','vnc_motor'):
                keep = np.flatnonzero((self.sup==kind)&(score>0))
                order = np.lexsort((keep,-score[keep].astype(float)))
                self.groups[f'{dn}_{kind}'] = keep[order[:12]]

    def identity(self,unit):
        return dict(index=int(unit),bodyId=int(self.body[unit]),type=str(self.typ[unit]),side=str(self.side[unit]),
                    superclass=str(self.sup[unit]),cell_class=str(self.class_[unit]),transmitter=str(self.nt[unit]),sign=int(self.sign[unit]))

    def neighbors(self,unit,incoming):
        matrix = self.upstream if incoming else self.adj
        sl = slice(matrix.indptr[unit],matrix.indptr[unit+1])
        return matrix.indices[sl],matrix.data[sl]

    def top(self,unit,incoming):
        ids,weights = self.neighbors(unit,incoming)
        rank = np.lexsort((ids,-weights.astype(float)))[:8]
        return [self.identity(ids[i])|{'synapses':int(weights[i])} for i in rank]

    def find_paths(self):
        result = []
        for visual in VISUAL:
            for motor in MOTOR:
                for source in self.groups[visual]:
                    children,w1 = self.neighbors(source,False)
                    for destination in self.groups[motor]:
                        direct = w1[children==destination]
                        if len(direct):
                            result.append(dict(visual=visual,motor=motor,indices=[int(source),int(destination)],
                                               bodyIds=[int(self.body[source]),int(self.body[destination])],contacts=[int(direct[0])]))
                        parents,w2 = self.neighbors(destination,True)
                        both,index_l,index_r = np.intersect1d(children,parents,return_indices=True)
                        legitimate = (self.sign[both]!=0)&np.isin(self.sup[both],['visual_projection','cb_intrinsic','descending_neuron','cb_efferent','visual_projection_tbc'])
                        keep = np.flatnonzero(legitimate & (w1[index_l]>=2)&(w2[index_r]>=2))
                        strength = np.minimum(w1[index_l[keep]],w2[index_r[keep]])
                        for j in keep[np.argsort(-strength.astype(float),kind='stable')[:3]]:
                            relay = int(both[j])
                            route = [int(source),relay,int(destination)]
                            result.append(dict(visual=visual,motor=motor,indices=route,bodyIds=self.body[route].astype(int).tolist(),
                                               contacts=[int(w1[index_l[j]]),int(w2[index_r[j]])],relay=str(self.typ[relay])))
        return sorted(result,key=lambda r:(r['visual'],r['motor'],-min(r['contacts']),len(r['contacts']),r['indices']))


def main(output):
    output.mkdir(parents=True,exist_ok=False)
    graph = read_compiled(GRAPH,verify=True)
    m = Map(graph)
    pathways = m.find_paths()
    base = {}; relays = set()
    for route in pathways:
        key = (route['visual'],route['motor'])
        used = base.setdefault(key,[])
        if len(used)<5:
            used.append(route)
            if len(route['indices'])==3:
                relays.add(route['indices'][1])
    m.groups['path_relays'] = np.asarray(sorted(relays),dtype=np.int64)
    groups = {name:[m.identity(i)|{'upstream':m.top(i,True),'downstream':m.top(i,False)} for i in units]
              for name,units in m.groups.items()}
    save(output/'mapping.json',{'groups':groups,'routes':[r for values in base.values() for r in values],
                               'all_route_count':len(pathways),'same_type_matching':'Exact local type only. Cross-dataset individual-cell equivalence not inferred.',
                               'absent_groups':[name for name in NAMES if not len(m.groups[name])]})
    np.savez_compressed(output/'group_indices.npz',**m.groups)
    print({k:len(v) for k,v in groups.items()},'pathways',len(pathways),flush=True)
    for name in NAMES:
        print(name,[(r['bodyId'],r['side'],r['transmitter']) for r in groups[name]][:16],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    main(parser.parse_args().output)
