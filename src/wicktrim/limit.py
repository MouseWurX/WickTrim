"""--max-hours: a run on a rented machine ends in time. It stops at the limit, and before it once the first real tests show that it can't make it. What was
tested is kept, so the same command with a higher limit goes on from there."""
import os
import threading
import time

from . import core

OVER = 5        # exit code
ENOUGH = 50     # tests that the time of the rest may be judged by: they are in a mixed order


class Over(SystemExit):
    pass


def money(hours, price):
    return f", ${hours * price:.2f} at ${price:.2f} an hour" if price else ""


class Limit:
    def __init__(self, hours=None, price=None, now=time.time):
        self.hours, self.price, self.now, self.start, self.told = hours, price, now, now(), False

    def spent(self):
        return (self.now() - self.start) / 3600

    def forecast(self, done, minutes_left, rounds_left=0, minutes_of_one=0):
        """after the first tests: what to tell the person, once, or None. Raises Over if the tests alone would pass the limit"""
        if self.told or done < ENOUGH:
            return None
        self.told = True
        left = (minutes_left + rounds_left * minutes_of_one) / 60
        whole = self.spent() + left
        what = f"the tests of all parts will take about {left:.1f} hours more{money(left, self.price)}. Planning, checking and rounding come after that"
        if self.hours and whole > self.hours:
            raise Over(f"Stopped: {what}. That is over the limit of {self.hours:g} hours, {self.spent():.1f} of them used. Nothing is lost: the same command with a higher --max-hours goes on from here.")
        return what

    def watch(self, end=os._exit, say=print):
        """stop the program when the time is up, whatever it is doing"""
        if not self.hours:
            return None

        def stop():
            say(f"\nStopped: {self.hours:g} hours are up{money(self.hours, self.price)}. What is done is kept: the same command goes on from here.")
            core.stop_child()
            end(OVER)
        t = threading.Timer(self.hours * 3600, stop)
        t.daemon = True
        t.start()
        return t
