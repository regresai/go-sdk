# Regres.ai Go SDK

Go SDK for [Regres.ai](https://regres.ai) spot auditing. Samples production AI inputs/outputs and sends them for accuracy monitoring and review.

## Install

```bash
go get github.com/regresai/go-sdk
```

## Usage

```go
import regresai "github.com/regresai/go-sdk"

client, err := regresai.New(regresai.Config{
    APIKey:    os.Getenv("REGRESAI_API_KEY"),
    ProjectID: os.Getenv("REGRESAI_PROJECT_ID"),
    SampleRate: 0.10,
})
defer client.Close()

client.Record(ctx, regresai.Entry{
    Input:        input,
    Output:       result,
    ModelVersion: "gpt-4o",
})
```

## Sampling Strategies

- **random** (default) — uniform probability sampling
- **confidence** — samples low-confidence outputs more frequently
- **stratified** — proportional sampling across field-based strata
- **composite** — combines confidence + stratified

## License

MIT
