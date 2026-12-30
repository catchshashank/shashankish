# Shashank-ish: the grammar (first-degree implementation)

A creator's history is one text. Each line is one sentence, opening with `[EVT]` and
closing with `[/EVT]`.

```
[EVT] SIGNUP day=0 U0 (0 0) [/EVT]
[EVT] FOLLOW day=d SRC (in out) DST (in out) [+NODES] (user in out)… [/+NODES] [+EDGES] (follower followed day)… [/+EDGES] [/EVT]
[EVT] UNFOLLOW day=d SRC (in out) DST (in out) [-NODES] user… [/-NODES] [-EDGES] (follower followed)… [/-EDGES] [/EVT]
[EVT] STATUS day=d [UPD] (user in out)… [/UPD] [/EVT]
[EVT] GRAPH day=d [NODES] (user in out)… [/NODES] [EDGES] (follower followed day)… [/EDGES] [/EVT]
```

1. The network is the creator (U0), every user who follows the creator or whom the creator follows, and all follows among them. The grammar is the same for any depth; the first degree is a computational choice.
2. `day` counts days since the creator's sign-up. Tie dates can be negative (made before the sign-up).
3. The second word is the action: `FOLLOW`, `UNFOLLOW`, `STATUS` or `GRAPH`. No word names the structure; who is the creator and who is new is read from the ids.
4. Word order is fixed: action, day, source with (followers followings), target with (followers followings). The creator's id is always written.
5. (followers followings) are platform-wide counts just before the event. Changes among second-degree users reach the text only through these counts.
6. `FOLLOW`: `[+NODES]` lists who enters, with counts (at most one user; written even when empty). `[+EDGES]` lists the new tie, then every older tie between the newcomer and the network, as (follower followed day-made).
7. `UNFOLLOW`: `[-NODES]` lists who leaves (at most one; written even when empty). `[-EDGES]` lists the cut tie, then every tie of the leaver.
8. `STATUS`, every 7 days: the first-degree users whose counts changed since last written, with values at the start of that day.
9. `GRAPH`, every 28 days: the whole network. Users are listed in the order they entered, edges from the creator first.
10. After a quiet spell, before the next event: one `GRAPH` (for the latest 28-day mark passed, if any), then one `STATUS` (for the latest 7-day mark, if later than the `GRAPH`).
11. A tie between two users who are not both in the network is never written. It is remembered and revealed by rule 6 when its outside end enters.
12. Users are numbered per text: U0 is the creator, then U1, U2, … by first appearance. A user who leaves and returns keeps their number. A text may also start with a `GRAPH` sentence instead of `SIGNUP`.

`src/shashankish/language.py` implements this. `tests/test_language.py` checks four things on 200 random histories with heavy churn:
- the fast writer produces the same text as a slow reference that recomputes the network from scratch after every event;
- decoding a text gives back the true network;
- every `GRAPH` line equals the network decoded from the text before it;
- a text restarted from any `GRAPH` line decodes to the true network.
