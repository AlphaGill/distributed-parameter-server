class Task:

    def __init__(self, future):
        self.future = future

    def wait(self, timeInMs=None):
        if timeInMs is None:
            return self.future.result()
        else:
            timeInSec = timeInMs / 1000
            return self.future.result(timeInSec)
        
    def done(self):
        return self.future.done()