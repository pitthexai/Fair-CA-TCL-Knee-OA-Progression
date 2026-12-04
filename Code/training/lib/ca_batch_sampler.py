
import math
import random


class EventStratifiedBatchSampler:
    def __init__(self, events, batch_size, seed=17):
        self.events = list(events)
        if len(self.events) < 2 or batch_size < 2 or any(x not in (0, 1) for x in self.events):
            raise ValueError('Need binary events, >=2 observations and batch_size>=2')
        self.batch_size, self.seed, self.epoch = batch_size, seed, 0

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __len__(self):
        # Avoid singleton batches; exceptionally permits batch_size+1 for N=odd, B=2.
        return min(math.ceil(len(self.events)/self.batch_size), len(self.events)//2)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        groups = [[i for i, e in enumerate(self.events) if e == label] for label in (1, 0)]
        for group in groups:
            rng.shuffle(group)
        n_batches = len(self)
        sizes = [len(self.events)//n_batches + (i < len(self.events)%n_batches) for i in range(n_batches)]
        batches = [[] for _ in sizes]
        order = list(range(n_batches))
        rng.shuffle(order)
        cursor = 0
        for group in groups:
            for index in group:
                while len(batches[order[cursor % n_batches]]) >= sizes[order[cursor % n_batches]]:
                    cursor += 1
                batches[order[cursor % n_batches]].append(index)
                cursor += 1
        for batch in batches:
            rng.shuffle(batch)
        rng.shuffle(batches)
        yield from batches
