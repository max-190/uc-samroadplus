from __future__ import annotations

from statistics import mean, stdev
from timeit import default_timer as timer


class Timer:
    def __init__(self,
                 name: str,
                 subtimers: list[Timer] | None = None):
        """
            Initialize a timer or a timer group.

            Parameters
            ----------
                name : str
                    Name of the timer or group.
                subtimers : list[Timer]
                    List of subtimers. This Timer will become a group.

            Note
            ----
            If Timer instance is a group, methods `t.start()` and `t.stop()` may
            still be called, but their results will not be shown when printed.
        """
        self.name = name
        self.subtimers = subtimers
        self.max_len = 0
        if self.subtimers is not None:
            if type(self.subtimers) is not list:
                raise TypeError(f"Expected list, got: {type(self.subtimers).__name__}")
            for t in self.subtimers:
                if type(t) is not Timer:
                    raise TypeError(f"Element at position {t} is {type(t).__name__}, but expected Timer.")

            self.max_len = max(len(t.name) for t in self.subtimers)

        self.start_time = timer()
        self.total_time = 0.0
        self.durations = []



    def start(self) -> None:
        """
            Start this timer.
        """
        self.start_time = timer()


    def stop(self) -> float:
        """
            Stop this timer.

            Returns
            -------
                result : float
                    Elapsed time since `t.start()` was last called.

            Note
            ----
            Start time is not reset when this method is called. Calling
            `t.stop()` multiple times after a single call to `t.start()` may
            show incorrect averages when printed.
        """
        diff = timer() - self.start_time
        self.durations.append(diff)
        self.total_time += diff
        return diff


    def get_total(self) -> float:
        """
            Get total time accumulated for this timer or group.

            Returns
            -------
                result : float
                    Total elapsed time in seconds.
        """
        if self.subtimers is None:
            return self.total_time

        return sum(t.get_total() for t in self.subtimers)


    def get_mean_std(self) -> tuple[float, float]:
        """
            Return mean and standard deviation for this timer.

            Returns
            -------
                mean : float
                    Mean of this timer's accumulated runs.
                std : float
                    Standard deviation of this timer's accumulated runs.
        """
        if self.subtimers is not None:
            raise RuntimeError("This method should not be called on timer groups.")

        m = mean(self.durations)
        std = stdev(self.durations) if len(self.durations) > 1 else 0.0

        return m, std


    def print(self,
              prec: int = 3) -> None:
        """
            Print accumulated results recursively.

            Parameters
            ----------
                prec : int
                    Precision of printed results.
        """
        self._print(prec=prec)


    def _print(self,
               prefix: str = "",
               is_last: bool = True,
               is_root: bool = True,
               max_len: int = 0,
               prec: int = 3) -> None:
        """
            Inner printing function. Please call `t.print()` instead.
        """
        if self.subtimers is None: # Leaf timer
            if not is_root:
                prefix = self._get_prefix(prefix, is_last)
            mean, std = self.get_mean_std()
            print(f"{prefix}{self.name:<{max_len}}: {self.get_total():,.{prec}f}s (μ = {mean:,.{prec}f} ± {std:,.{prec}f})")
            return


        group_prefix = "" if is_root else self._get_prefix(prefix, is_last)
        print(f"{group_prefix}{self.name}: {self.get_total():,.{prec}f}s")
        if not is_root:
            prefix += ("  " if is_last else "│ ")

        max_len = self.max_len

        for i, t in enumerate(self.subtimers, start=1):
            is_last = (i == len(self.subtimers))
            t._print(prefix, is_last, False, max_len, prec)



    def add_timer(self,
                  t: str | Timer) -> Timer:
        """
            Add a timer to this group. Sub-timer order is maintained.

            Parameters
            ----------
                t : str | Timer
                    Name of timer to add or Timer instance.

            Returns
            -------
            t : Timer
                Added timer instance.

            Note
            ----
            Any data present in Timer instance is preserved.
        """
        if type(t) is str:
            t = Timer(t)
            self.subtimers.append(t)
        elif type(t) is Timer:
            self.subtimers.append(t)
        else:
            raise TypeError(f"Expected str or Timer, got: {type(t).__name__}")

        self.max_len = max(self.max_len, len(t.name))

        return t


    def reset(self) -> None:
        """
            Recursively reset timer.
        """
        self.total_time = 0.0
        self.durations = []
        if self.subtimers is not None:
            for t in self.subtimers:
                t.reset()


    @staticmethod
    def _get_prefix(prefix: str,
                        is_last: bool = True):
        return prefix + ("└─" if is_last else "├─")