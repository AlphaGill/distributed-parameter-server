class Task:

    def __init__(self, future):
        self.future = future

    def wait(self, timeInMs=None):
        list_future = []
        for future in self.future:
            if timeInMs is None:
                result = future.result()
            else:
                timeInSec = timeInMs / 1000
                result = future.result(timeInSec)
            list_future.extend(result.values)

        return list_future
        
    def done(self):
        for future in self.future:
            if not future.done():
                return False
        return True