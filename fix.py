with open('main.py', 'r') as f:
    content = f.read()

# Fix Z-Axis bounce mapping logically
# Currently the code maps ALL positions to mini_court at line 144 before we know the events.
# We should map positions AFTER extracting events or pass events to it.
# Actually, the logic around 177: `if events[i] != "bounce" and mini_court_positions: mini_court_positions[i] = None`
# effectively ensures only bounce positions remain. But earlier, in speed_analysis,
# speed relies on `mini_court_positions`. If we nullify them, speed could be affected,
# or wait, calculate_ball_speed is called on lines 164-165, BEFORE we nullify non-bounce positions.
# This means high balls are mapped as out-of-bounds, affecting speed and other things?
# Actually, the prompt says: "Update the logic to only trigger court-position mapping during a bounce event (lowest Y-coordinate in a trajectory arc)"
# So let's re-order the mapping so it ONLY happens for bounce events.
import re

content = content.replace(
'''    print("Mapping to mini court...")
    from mini_court.mini_court_mapper import map_to_mini_court
    from mini_court.draw_mini_court import draw_mini_court

    # We map all positions to the mini court
    mini_court_positions = map_to_mini_court(interpolated_positions, keypoints)''',
'''    print("Mapping to mini court...")
    from mini_court.mini_court_mapper import map_to_mini_court
    from mini_court.draw_mini_court import draw_mini_court''')

content = content.replace(
'''    print("Detecting Events with Bi-LSTM...")
    from event_detector.event_classifier import classify_events
    events = classify_events(lstm_features_df)''',
'''    print("Detecting Events with Bi-LSTM...")
    from event_detector.event_classifier import classify_events
    events = classify_events(lstm_features_df)

    # Z-Axis Fix: Only trigger court-position mapping during a bounce event
    # We pass only the positions that correspond to a bounce.
    bounce_positions = [pos if ev == "bounce" else {} for pos, ev in zip(interpolated_positions, events)]
    mini_court_positions = map_to_mini_court(bounce_positions, keypoints)''')

content = content.replace(
'''    # Z-Axis Fix: Only map position during a bounce to avoid out-of-bounds mapping for high balls
    for i in range(len(frames)):
        if events[i] != "bounce" and mini_court_positions:
            mini_court_positions[i] = None''',
'''    # Z-Axis mapping is already restricted to bounces''')

with open('main.py', 'w') as f:
    f.write(content)
