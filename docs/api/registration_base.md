# Registration Base Interface

## 1. Overview

AS3R provides a common interface for image registration algorithms through the `BaseRegistration` abstract base class.

The module defines two main components:

- `RegistrationResult`: A standardized data structure for storing registration results.
- `BaseRegistration`: An abstract interface that defines the common registration workflow.

This design allows different registration algorithms to share a consistent input and output interface.

**Implementation:** `src/as3r/registration/base.py`

**Category:** Registration API / Software Architecture

## 2. Design Motivation

Different image registration algorithms may use different mathematical models and optimization strategies.

For example:

- Affine registration estimates a global geometric transformation.
- Feature-based registration establishes correspondences between image features.
- Intensity-based registration optimizes image similarity.
- Non-rigid registration models spatially varying deformations.

Despite their differences, these algorithms share several common requirements:

1. Accept moving and reference images.
2. Estimate a transformation.
3. Generate a registered image.
4. Identify valid overlapping regions.
5. Return registration metadata.

AS3R uses a common interface to standardize these operations.

## 3. RegistrationResult

`RegistrationResult` is a Python dataclass that stores the output of an image registration operation.

### Attributes

| Attribute | Type | Description |
|---|---|---|
| `registered_moving` | `numpy.ndarray` | Registered moving image |
| `transform` | `numpy.ndarray` | Estimated transformation matrix |
| `overlap_mask` | `numpy.ndarray` | Boolean mask identifying valid overlapping pixels |
| `method` | `str` | Registration method identifier |
| `metadata` | `dict` | Additional registration parameters and statistics |

### Data Validation

The `__post_init__()` method performs the following checks:

1. Converts the registered image into a NumPy array.
2. Converts the transformation matrix to `float64`.
3. Converts the overlap mask to Boolean.
4. Ensures that the registered image is two-dimensional.
5. Accepts transformation matrices with shapes `(2, 3)` or `(3, 3)`.
6. Checks that the transformation matrix contains finite values.
7. Ensures that the overlap mask has the same dimensions as the registered image.
8. Ensures that the method identifier is not empty.

The metadata dictionary uses `default_factory=dict` to create an independent dictionary for each result instance.

## 4. BaseRegistration

`BaseRegistration` is an abstract base class inherited from Python's `ABC`.

It defines the common interface for all registration algorithms.

### 4.1 Coordinate Convention

AS3R adopts the following coordinate convention:

- Moving image: The image to be transformed.
- Reference image: The target coordinate system.

The transformation maps moving image coordinates into reference image coordinates.

For the current AFM-SEM workflow:

- Moving image: AFM.
- Reference image: SEM.

The registered moving image has the same spatial dimensions as the reference image.

### 4.2 register()

The `register()` method provides the common registration entry point.

Its responsibilities include:

1. Validating the moving image.
2. Validating the reference image.
3. Calling the algorithm-specific `_register()` method.
4. Checking the returned object type.
5. Verifying that the registered image dimensions match the reference image.
6. Returning the registration result.

This separates common input/output handling from algorithm-specific implementation.

### 4.3 _register()

The `_register()` method is decorated with `@abstractmethod`.

Each concrete registration algorithm must implement this method.

For example:

```python
class ManualAffineRegistration(BaseRegistration):

    def _register(
        self,
        moving,
        reference,
        **kwargs,
    ):
        # Algorithm-specific implementation
        ...
```

The base class does not specify how the transformation must be estimated.

This allows different algorithms to use different registration strategies while maintaining the same interface.

### 4.4 _validate_image()

The static method `_validate_image()` checks registration input images.

The current implementation verifies that:

- The input can be converted into a NumPy array.
- The image is two-dimensional.
- The image is not empty.
- The image contains numeric values.
- At least one pixel contains a finite value.

The method returns the validated NumPy array.

## 5. Registration Workflow

The common registration workflow is:

```text
       Moving Image
             │
             │
       Reference Image
             │
             ▼
       register()
             │
             ▼
       Input Validation
             │
             ▼
       _register()
             │
             ▼
    Algorithm-specific
       Registration
             │
             ▼
     RegistrationResult
             │
             ▼
      Output Validation
             │
             ▼
     Registration Result
```

## 6. Extending the Registration Module

To introduce a new registration algorithm:

1. Create a new Python module under `src/as3r/registration/`.
2. Inherit from `BaseRegistration`.
3. Define a unique method name.
4. Implement the `_register()` method.
5. Return a `RegistrationResult` instance.
6. Ensure that the registered image has the same dimensions as the reference image.

This design allows additional registration algorithms to be integrated without changing the common registration interface.

## 7. Advantages

- Provides a consistent interface for different registration algorithms.
- Separates common validation from algorithm-specific operations.
- Standardizes registration outputs.
- Simplifies the integration of future algorithms.
- Reduces duplicated input/output handling code.

## 8. Implementation Considerations

The current implementation performs basic structural validation.

It does not currently guarantee that:

- The registered image contains only finite values.
- The transformation matrix is invertible.
- A 3 × 3 transformation matrix satisfies the homogeneous affine transformation constraints.
- The metadata dictionary contains specific required fields.
- The transformation produces physically correct image alignment.

These properties may require additional validation depending on the requirements of future registration algorithms.

## 9. Implementation Provenance

This module is a project-specific software interface developed for AS3R.

It uses:

- Python `abc` for abstract base classes.
- Python `dataclasses` for structured result storage.
- NumPy for array conversion and validation.

No external image registration algorithm is implemented in this file.

The interface is designed to support the integration of independently implemented registration methods.

## 10. Related Modules

- `src/as3r/registration/manual_affine.py`: Manual landmark-based affine registration using RANSAC.
- `src/as3r/registration/landmarks.py`: Manual landmark selection and landmark data handling.