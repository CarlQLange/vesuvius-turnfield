"""Steps carry their name here. Nothing else is needed to run them one after another."""


def maker(name, **about):
    return lambda step: step
