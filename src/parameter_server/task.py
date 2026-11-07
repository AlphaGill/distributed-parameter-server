class Task:

    def __init__(self, future, original_keys=None, result_keys=None):
        self.future = future
        self.original_keys = original_keys
        self.result_keys = result_keys

    def wait(self, timeInMs=None):
        list_future = []
        for future in self.future:
            if timeInMs is None:
                result = future.result()
            else:
                timeInSec = timeInMs / 1000
                result = future.result(timeInSec)
            if hasattr(result, "values"):
                list_future.extend(result.values)
            else:
                list_future.append(result)

        if self.original_keys is not None:
            if(len(self.original_keys) != len(self.result_keys)):
                raise ValueError("Some keys were not routed.")
            if(len(list_future) != len(self.original_keys)):
                raise ValueError("Returned values do not match the requested keys.")
            else:
                value_by_key = dict(zip(self.result_keys, list_future))
                return [value_by_key[k] for k in self.original_keys]

        return list_future
        
    def done(self):
        for future in self.future:
            if not future.done():
                return False
        return True