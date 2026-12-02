"""A realistic exchange game for self-play: a continuous limit order book with
maker-taker fees, any order size, several orders and cancels per turn, and
scripted background traders.

``book.py`` is the matching engine, ``market.py`` the game around it and
``traders.py`` the scripted strategies that can sit in an agent's seat.
"""
