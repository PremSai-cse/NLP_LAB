subjects = ["the boys","The girls"]
verbs = ["reads","likes"]
objects = ["a book", "python"]
for s in subjects:
    for v in verbs:
        for o in objects:
            print(f"{s} {v} {o}.")