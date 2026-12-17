"""Read-through NPZ memoization; preserves the exact requested arrays and keys."""
class CachedArrays:
    def __init__(self,archive):
        self.archive=archive
        self.files=archive.files
        self.cache={}
    def __getitem__(self,key):
        if key not in self.cache:self.cache[key]=self.archive[key]
        return self.cache[key]
