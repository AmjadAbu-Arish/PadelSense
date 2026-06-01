from rule_engine.referee_engine import RefereeEngine

def apply_rules(events, ball_positions):
    print("Applying padel rules...")
    engine = RefereeEngine()
    decisions = []
    for event, pos in zip(events, ball_positions):
        decision = engine.update_state(event, pos)
        decisions.append(decision)
    return decisions
