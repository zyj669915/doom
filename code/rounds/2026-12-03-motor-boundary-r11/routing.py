"""Switch ownership of a small native E2 module without replacing the global queue."""
import torch


class NativeBoundarySwitch:
    def __init__(self, engine, module, output_targets, start, end):
        self.engine = engine
        self.module = module
        self.targets = output_targets
        self.start = start
        self.end = end
        self.enabled = False
        self.transitions = []
        self.target_free = []
        self.base_deliver = engine._deliver
        self.params = engine.params
        self.decays = self.params.decay()

    def _track_deliver(self, source):
        incoming = self.base_deliver(source)
        self.local_input = incoming[self.module]
        return incoming

    def _switch(self, state, enable):
        pending = [slot.numel() for slot in state.pending]
        if enable:
            if self.params.adaptation_mv or state.drive.events or len(state.act_np) or len(state.mod_np):
                raise RuntimeError('Diagnostic ownership transfer requires the unmodified E2 reset drive')
            if torch.any(state.mute[self.module]):
                raise RuntimeError('Module contains a muted neuron')
            self.refractory = state.refractory[self.module].clone()
            state.refractory[self.module] = torch.iinfo(torch.int64).max//2
            self.engine._deliver = self._track_deliver
        else:
            state.refractory[self.module] = self.refractory
            del self.engine._deliver
        self.enabled = enable
        self.transitions.append(dict(step=state.k, owner='module' if enable else 'native',
                                     pending_counts=pending, voltage_mV=state.v[self.module].tolist(),
                                     g_mV=state.g[self.module].tolist(), last_spike_step=state.last[self.module].tolist()))

    def advance(self, state, bridge):
        k = state.k
        if k == self.start:
            self._switch(state, True)
        if k == self.end:
            self._switch(state, False)
        if not self.enabled:
            return self.engine.advance(state, bridge)

        # Each module cell is integrated only below. The native update masks these
        # cells as held refractory, and the rest of E2 proceeds unmodified.
        module = self.module
        a, b, c = self.decays
        p = self.params
        v, g, last = state.v[module], state.g[module], state.last[module]
        available = (k-last) >= self.refractory
        v = torch.where(available, p.v0_mv+(v-p.v0_mv)*a+g*c, v)
        g = torch.where(available, g*b, g)
        local_fired = available & (v > p.v_th_mv)
        available &= ~local_fired
        elsewhere = self.engine.advance(state, bridge)
        g = g+self.local_input*available
        g = g+bridge[module]*available
        state.v[module] = torch.where(local_fired, p.v_rst_mv, v)
        state.g[module] = torch.where(local_fired, 0., g)
        state.last[module] = torch.where(local_fired, k, last)
        local = module[local_fired]
        if local.numel():
            merged = torch.cat((elsewhere, local)).sort().values
            state.pending[-1] = torch.cat((state.pending[-1], local)).sort().values
            state.spikes[-1] = merged
        else:
            merged = elsewhere
        self.target_free.append((k-state.last[self.targets]) >= state.refractory[self.targets])
        return merged
