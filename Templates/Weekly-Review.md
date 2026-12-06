---
week: <% tp.date.now("gggg-[W]ww") %>
---

# Weekly review <% tp.date.now("gggg-[W]ww") %>

## Time studied this week

```dataview
TABLE WITHOUT ID file.link AS Day, minutes AS Minutes, confidence AS Confidence
FROM "Study-Log"
WHERE date >= date(today) - dur(7 days) AND minutes
SORT date ASC
```

## What stuck

- 

## What did not, and why

- 

## Plan for next week

- [ ] 
