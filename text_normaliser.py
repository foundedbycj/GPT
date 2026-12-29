class TextNormaliser:

    def tokenise (data):
        text = []
        for sentence in data:
            token = sentence.lower().split()
            text.append(token)


        return text


        