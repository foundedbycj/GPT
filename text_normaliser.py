class TextNormaliser:

    def tokenise (data):
        text = []
        for sentence in data:
            token = sentence.lower().split()
            text.append(token)


        return text

    def encode_text(vocab,data):
        series = []
        sentences = []
        
        for sentence in data:
            for word in sentence:
                if word not in vocab:
                    series.append(vocab.get(word,vocab["<UNK>"]))
            sentences.append(series)



        return sentences