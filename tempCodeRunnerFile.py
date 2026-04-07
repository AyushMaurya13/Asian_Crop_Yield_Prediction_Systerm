if __name__ == "__main__":
    df = make_cambodia(N_SAMPLES, SEED)
    # Print CSV content (so you can save it as Cambodia.csv)
    print(df.to_csv(index=False))